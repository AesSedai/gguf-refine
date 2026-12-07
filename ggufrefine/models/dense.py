"""Adapter for any model captured with ggufrefine.capture.ggml (or .hf): groups and Hessians from merged Gram splits,
weights from a GGUF of the reference precision, stock codes read from the untouched stock GGUF (--stock).

Groups: each Gram input group (tensors that read one input) becomes one refine group when its tensors have equal row
counts and types (gate + up), else one group per tensor sharing that Hessian (q / k / v).
Types: each tensor keeps the type the stock file has (a llama-quantize preset mixes types); every IQ, K-quant and legacy
scalar type is refinable (engine.REFINABLE; F16 / BF16 / F32 and TQ types are left as they are). --type / --types instead refine to other types, with stock codes
requantized from the reference weights and --imatrix (quant.ggml: CUDA, CPU for types it lacks; output with --out only). Hessians:
H = sum_t x_t x_t^T of the train and test splits (<grams>/{train,test}/layer-<L>/). A layer is refined in one driver
call. Fails if the requested layers hold nothing to refine.

    python -m ggufrefine.models.dense --gguf BF16.gguf --grams GRAMS --stock STOCK.gguf \\
        --write-gguf COPY-OF-STOCK.gguf --results R.jsonl [--layers 0-47] [--only attn_q,ffn_down]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .. import ggufio
from ..capture.grams import tri_len, unpack_tri
from ..refine import driver
from ..refine import engine
from ..refine.problem import GgufCodes, Group, RequantizedCodes


def role(name):
    return re.sub(r"^blk\.\d+\.", "", name).removesuffix(".weight")


class GramSplits:
    """merged Gram splits: meta per layer, and Hessian loads (one layer cached on the device)"""

    def __init__(self, root, dev="cuda:0", train="train", test="test"):
        self.root, self.dev, self.split = Path(root), torch.device(dev), (train, test)
        self.layer, self.cache = None, {}

    def meta(self, layer):
        with open(self.root / self.split[0] / f"layer-{layer}" / "meta.json") as fh:
            return json.load(fh)

    def layers(self):
        return sorted(int(p.name.split("-")[1]) for p in (self.root / self.split[0]).glob("layer-*") if p.name[6:].isdigit())

    def other_layers(self):
        """captured groups outside the numbered blocks (e.g. "output")"""
        return sorted(p.name[6:] for p in (self.root / self.split[0]).glob("layer-*") if not p.name[6:].isdigit())

    def _read(self, split, layer, g, K):
        d = self.root / split / f"layer-{layer}"
        tri = np.fromfile(d / f"{g}.tri.f32", np.float32)
        assert tri.size == tri_len(K), (d, g, tri.size)
        return torch.from_numpy(unpack_tri(tri.astype(np.float64), K).astype(np.float32)).to(self.dev)

    def hessian(self, layer, g, K):
        if self.layer != layer:
            self.cache, self.layer = {}, layer
            torch.cuda.empty_cache()
        if g not in self.cache:
            self.cache[g] = tuple(self._read(s, layer, g, K) for s in self.split)
        return self.cache[g]


REFINABLE = tuple(engine.REFINABLE)


def groups(layer, splits, info, only=None, type_of=None):
    """-> ([Group], {group key: Gram group name}); type_of(name) -> type, or None to leave the tensor out"""
    out, src = [], {}
    for g, m in splits.meta(layer)["groups"].items():
        names = [n for n in m["weights"] if (only is None or role(n) in only) and (type_of is None or type_of(n))]
        if not names:
            continue
        rows = [info[n].rows for n in names]
        same = len(set(rows)) == 1 and (type_of is None or len({type_of(n) for n in names}) == 1)
        parts = [names] if same else [[n] for n in names]
        for p in parts:
            key = "+".join(role(n) for n in p)
            out.append(Group(layer, key, tuple(p), 1, m["K"], tuple(info[n].rows for n in p), len(out)))
            src[key] = (g, m["K"], m["n"])
    return out, src


class Hessians:
    def __init__(self, splits, src):
        self.splits, self.src = splits, src

    def load(self, layer, groups_, e):
        out = {}
        for g in groups_:
            name, K, n = self.src[g.key]
            out[g.key] = self.splits.hessian(layer, name, K)
            out["rows"] = n
        return out


class GgufWeights:
    def __init__(self, path):
        self.g = ggufio.SplitGguf(path)                                      # a split reference is read whole

    def weights(self, name, e):
        return self.g.weights(name, e)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True, help="reference-precision GGUF (BF16 / F16 / F32; first shard of a split one)")
    ap.add_argument("--grams", type=Path, required=True, help="merge_grams output (train / test splits)")
    ap.add_argument("--stock", type=Path, default=None, help="the stock GGUF (read only): stock codes and types")
    ap.add_argument("--imatrix", type=Path, default=None, help="with --type / --types: the imatrix to requantize with")
    ap.add_argument("--type", default=None, help="one type for every refined tensor (default: each tensor's stock type)")
    ap.add_argument("--types", default="", help="per role, e.g. attn_q=IQ2_XS,ffn_down=IQ3_XXS (overrides --type)")
    ap.add_argument("--only", default="", help="comma list of roles to refine (default: all captured)")
    ap.add_argument("--layers", default="", help="e.g. 0-47 (default: every captured layer)")
    ap.add_argument("--other", default="", help="captured groups outside the numbered layers to refine as well, after them "
                    "(e.g. output); comma list, or 'all'")
    ap.add_argument("--write-gguf", type=Path, default=None, help="stock GGUF of the same recipe, refined in place")
    ap.add_argument("--out", type=Path, default=None, help="or write <tensor>-e0.npy here")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--sweeps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="visit-order seed")
    ap.add_argument("--noise", default="", help="SCALE:NOISY:CLEAN annealed target noise, e.g. 0.25:24:8 (default: greedy)")
    ap.add_argument("--noise-roles", default="*", help="comma list of group keys the noise applies to (default: all)")
    ap.add_argument("--quant-threads", type=int, default=16)
    ap.add_argument("--allow-empty", action="store_true", help="exit 0 when the requested layers hold nothing to "
                    "refine (a shard of a larger run, whose caller checks the total)")
    a = ap.parse_args(argv)
    info = ggufio.SplitGguf(a.gguf).info
    splits = GramSplits(a.grams)
    only = set(a.only.split(",")) if a.only else None
    per_role = dict(kv.split("=") for kv in a.types.split(",")) if a.types else {}
    weights = GgufWeights(a.gguf)
    if a.type or per_role:
        if not a.imatrix or not a.out or a.write_gguf:
            ap.error("--type / --types requantize the stock codes: give --imatrix and --out (not --write-gguf)")

        def type_of(n):
            return per_role.get(role(n), a.type)
        stock = RequantizedCodes(weights, ggufio.Imatrix(a.imatrix), a.quant_threads)
    else:
        if not a.stock:
            ap.error("--stock is required: the stock GGUF the codes and types come from")
        st = ggufio.Gguf(a.stock)
        stock_types = {n: ti.type for n, ti in st.info.items()}
        if a.write_gguf:
            if a.write_gguf.resolve() == a.stock.resolve() or os.path.samefile(a.write_gguf, a.stock):
                ap.error("--write-gguf must be a copy of --stock, not the stock file itself (or a link to it)")
            cp = ggufio.tensor_table(a.write_gguf)
            diff = [n for n in set(cp) | set(st.info) if n not in cp or n not in st.info
                    or (cp[n].type, cp[n].offset, cp[n].nbytes, cp[n].shape)
                    != (st.info[n].type, st.info[n].offset, st.info[n].nbytes, st.info[n].shape)]
            if diff:
                ap.error(f"{a.write_gguf} is not a copy of {a.stock}: {len(diff)} tensors differ in type / offset / size, "
                         f"e.g. {sorted(diff)[:3]}")

        def type_of(n):
            t = stock_types.get(n)
            return t if t in REFINABLE else None
        stock = GgufCodes(st)
        captured = {n for L in splits.layers() for m in splits.meta(L)["groups"].values() for n in m["weights"]}
        other = {n for L in splits.other_layers() for m in splits.meta(L)["groups"].values() for n in m["weights"]}
        uncaptured = sorted(f"{n} {t}" for n, t in stock_types.items() if t in REFINABLE and n not in captured | other)
        unscheduled = sorted(f"{n} {t}" for n, t in stock_types.items() if t in REFINABLE and n in other)
        if uncaptured:
            print(f"refinable-type tensors without Grams (left stock): {', '.join(uncaptured)}", flush=True)
        if unscheduled and not a.other:
            print(f"refinable-type tensors with Grams outside the numbered layers, left stock (refine them with "
                  f"--other): {', '.join(unscheduled)}", flush=True)
    sink = driver.GgufSink(a.write_gguf) if a.write_gguf else (driver.NpySink(a.out) if a.out else None)
    s = driver.Settings(lam=a.lam, sweeps=a.sweeps, seed=a.seed, noise=a.noise,
                        noise_groups=tuple(a.noise_roles.split(",")) if a.noise else (), batch=1, loaders=1, prefetch=1, tag={"split": "grams", **({"seed": a.seed} if a.seed else {})})   # one loader: GramSplits caches one layer
    layers = splits.layers()
    if a.layers:
        lo, hi = map(int, a.layers.split("-"))
        layers = [L for L in layers if lo <= L <= hi]
    if a.other:
        avail = splits.other_layers()
        extra = avail if a.other == "all" else a.other.split(",")
        missing = [o for o in extra if o not in avail]
        if missing:
            ap.error(f"--other {missing}: no such captured group (have {avail})")
        layers = layers + extra
    t0, n_ref = time.time(), 0
    for i, L in enumerate(layers):
        gs, src = groups(L, splits, info, only, type_of)
        if not gs:
            print(f"layer {L}: nothing to refine", flush=True)
            continue
        n_ref += sum(len(g.tensors) for g in gs)
        types = {}
        for g in gs:
            t = {type_of(n) for n in g.tensors}
            if len(t) != 1 or None in t:
                ap.error(f"{g.key}: no single type ({t}); give --type or --types for every role")
            types[g.key] = t.pop()
        driver.refine_layer(L, gs, types, weights, Hessians(splits, src), stock, s, a.results, sink)
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] layer {L} done ({i + 1}/{len(layers)}, {el / 60:.1f} min, "
              f"eta {el / (i + 1) * (len(layers) - i - 1) / 60:.1f} min)", flush=True)
    if n_ref == 0 and not a.allow_empty:
        raise SystemExit(f"nothing refined in layers {layers[0] if layers else '-'}..{layers[-1] if layers else '-'}: "
                         f"no captured tensor has a refinable type ({', '.join(REFINABLE)}) in the stock file")
    print(f"refined {n_ref} tensors in {len(layers)} layers", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
