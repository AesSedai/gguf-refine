"""Adapter for the routed experts of any llama.cpp MoE GGUF captured with ggufrefine.capture.moe: the expert
counterpart of models.dense (non-expert tensors: capture.ggml + models.dense).

Groups: one per Hessian of capture.moe (ffn_gate_up_exps: gate + up stacked on the layer input, or a fused
ffn_gate_up_exps tensor; ffn_down_exps on the activated hidden), refined when every tensor of the group has the same
refinable type in the stock file (gate and up of different types are refined one by one, sharing the Hessian);
expert tensors of other types stay stock. Weights from the reference GGUF (split GGUFs read whole), stock codes from
the stock GGUF, refined codes written into --write-gguf, a copy of the stock file (one file: merge a split stock with
llama-gguf-split --merge first). The test split's Hessians give the driver's test-nmse; without a test split the
train Hessian stands in, and that column is not held out.

    python -m ggufrefine.models.moe --gguf BF16-00001-of-00002.gguf --grams MOE-GRAMS --stock STOCK.gguf \\
        --write-gguf COPY-OF-STOCK.gguf --results R.jsonl [--layers 0-39]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .. import ggufio
from ..capture.grams import tri_len
from ..refine import driver
from ..refine.problem import GgufCodes, Group
from .dense import REFINABLE


class ExpertHessians:
    """load(layer, groups, e) -> {group key: (H_train, H_test) fp32 [K, K] on the device, rows...}"""

    def __init__(self, root, splits, dev="cuda:0"):
        self.root, self.splits, self.dev = Path(root), splits, torch.device(dev)
        self.layer, self.counts, self.iu = None, {}, {}

    def _tri(self, split, layer, key, K, e):
        n = tri_len(K)
        with open(self.root / split / f"layer-{layer}" / f"{key}.tri.f32", "rb") as fh:
            fh.seek(e * n * 4)
            tri = np.frombuffer(fh.read(n * 4), np.float32)
        if tri.size != n:
            raise ValueError(f"{split}/layer-{layer}/{key}.tri.f32: short read at expert {e}")
        if K not in self.iu:
            self.iu[K] = torch.triu_indices(K, K, device=self.dev)
        iu = self.iu[K]
        H = torch.zeros(K, K, device=self.dev, dtype=torch.float32)
        H[iu[0], iu[1]] = torch.from_numpy(tri.copy()).to(self.dev)
        return H + H.T - torch.diag(torch.diagonal(H))

    def load(self, layer, groups_, e):
        if self.layer != layer:
            self.counts = {s: np.load(self.root / s / f"layer-{layer}" / "counts.npy") for s in set(self.splits)}
            self.layer = layer
        tr, te = self.splits
        out = {"rows": int(self.counts[tr][e]), "rows_train": int(self.counts[tr][e]), "rows_test": int(self.counts[te][e])}
        for g in groups_:
            Htr = self._tri(tr, layer, g.key, g.K, e)
            out[g.key] = (Htr, Htr if te == tr else self._tri(te, layer, g.key, g.K, e))
        return out


def groups(layer, meta, info, stock_types):
    """-> ([Group], {group key: type}) for the refinable groups of one layer"""
    out, types = [], {}
    for key, m in meta["groups"].items():
        names = m["weights"]
        t = {stock_types.get(n) for n in names}
        parts = [(key, names)] if len(t) == 1 else [(key, [n]) for n in names]
        for k, p in parts:
            tt = stock_types.get(p[0])
            if tt not in REFINABLE:
                continue
            ti = info[p[0]]
            if len(p) == 1 and len(names) > 1:
                k = f"{key}:{p[0].split('.')[2]}"
            out.append(Group(layer, k, tuple(p), ti.n_experts, m["K"], tuple(info[n].rows for n in p), len(out)))
            types[k] = tt
    return out, types


class _KeyedHessians:
    """Group keys split per tensor ("ffn_gate_up_exps:ffn_gate_exps") read their group's Hessian"""

    def __init__(self, h):
        self.h = h

    def load(self, layer, groups_, e):
        base = {g.key.split(":")[0]: g for g in groups_}
        out = self.h.load(layer, [Group(g.layer, k, g.tensors, g.n_experts, g.K, g.rows, g.index) for k, g in base.items()], e)
        for g in groups_:
            out[g.key] = out[g.key.split(":")[0]]
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, required=True, help="reference-precision GGUF (first shard of a split one)")
    ap.add_argument("--grams", type=Path, required=True, help="capture.moe output")
    ap.add_argument("--stock", type=Path, required=True, help="the stock GGUF (read only): stock codes and types")
    ap.add_argument("--write-gguf", type=Path, default=None, help="copy of --stock, refined in place")
    ap.add_argument("--out", type=Path, default=None, help="or write <tensor>-e<E>.npy here")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--layers", default="", help="e.g. 0-39 (default: every captured layer)")
    ap.add_argument("--experts", default="", help="comma list (default: all)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--sweeps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="visit-order seed")
    ap.add_argument("--batch", type=int, default=16, help="experts refined per batch")
    ap.add_argument("--allow-empty", action="store_true", help="exit 0 when the requested layers hold nothing to refine")
    a = ap.parse_args(argv)
    if not (a.write_gguf or a.out):
        ap.error("give --write-gguf (a copy of --stock) or --out")
    ref = ggufio.SplitGguf(a.gguf)
    st = ggufio.SplitGguf(a.stock)
    stock_types = {n: ti.type for n, ti in st.info.items()}
    if a.write_gguf:
        if len(st.parts) > 1:
            ap.error(f"{a.stock} is split: merge it (llama-gguf-split --merge) and refine a copy of the merged file")
        if os.path.samefile(a.write_gguf, a.stock):
            ap.error("--write-gguf must be a copy of --stock, not the stock file itself (or a link to it)")
        cp = ggufio.tensor_table(a.write_gguf)
        diff = [n for n in set(cp) | set(st.info) if n not in cp or n not in st.info
                or (cp[n].type, cp[n].offset, cp[n].nbytes, cp[n].shape)
                != (st.info[n].type, st.info[n].offset, st.info[n].nbytes, st.info[n].shape)]
        if diff:
            ap.error(f"{a.write_gguf} is not a copy of {a.stock}: {len(diff)} tensors differ, e.g. {sorted(diff)[:3]}")
    have = sorted(p.name[6:] for p in (a.grams / "train").glob("layer-*") if (p / "meta.json").exists())
    layers = sorted(int(x) for x in have if x.isdigit())
    if a.layers:
        lo, hi = map(int, a.layers.split("-"))
        layers = [L for L in layers if lo <= L <= hi]
    test = "test" if all((a.grams / "test" / f"layer-{L}" / "meta.json").exists() for L in layers) else "train"
    if test == "train":
        print("no test split for every layer: test-nmse in the results is the train error", flush=True)
    captured = {n for L in layers for m in json.load(open(a.grams / "train" / f"layer-{L}" / "meta.json"))["groups"].values()
                for n in m["weights"]}
    left = sorted(f"{n} {t}" for n, t in stock_types.items() if t in REFINABLE and "_exps." in n and n not in captured
                  and n.split(".")[1].isdigit() and int(n.split(".")[1]) in layers)
    if left:
        print(f"refinable-type expert tensors without Hessians in these layers (left stock): {', '.join(left)}", flush=True)
    hs = _KeyedHessians(ExpertHessians(a.grams, ("train", test)))
    stock = GgufCodes(st)
    sink = driver.GgufSink(a.write_gguf) if a.write_gguf else driver.NpySink(a.out)
    s = driver.Settings(lam=a.lam, sweeps=a.sweeps, seed=a.seed, batch=a.batch, loaders=1, prefetch=1,
                        tag={"split": f"moe-grams-{test}", **({"seed": a.seed} if a.seed else {})})
    experts = [int(x) for x in a.experts.split(",")] if a.experts else None
    t0, n_ref = time.time(), 0
    for i, L in enumerate(layers):
        meta = json.load(open(a.grams / "train" / f"layer-{L}" / "meta.json"))
        gs, types = groups(L, meta, st.info, stock_types)
        if not gs:
            print(f"layer {L}: no refinable expert tensor", flush=True)
            continue
        n_ref += sum(len(g.tensors) for g in gs)
        driver.refine_layer(L, gs, types, ref, hs, stock, s, a.results, sink, experts)
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] layer {L} {types} done ({i + 1}/{len(layers)}, {el / 60:.1f} min, "
              f"eta {el / (i + 1) * (len(layers) - i - 1) / 60:.1f} min)", flush=True)
    if n_ref == 0 and not a.allow_empty:
        raise SystemExit(f"nothing refined: no captured expert tensor has a refinable type ({', '.join(REFINABLE)})")
    print(f"refined {n_ref} tensors in {len(layers)} layers", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
