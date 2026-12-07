"""Per-expert input Hessians of the routed MoE experts, captured from llama.cpp's own graph: the MUL_MAT_ID counterpart
of capture.ggml (which keeps MUL_MAT only, so the experts of a llama.cpp MoE are not captured there).

libllama-capture (native patches 0010 + 0012) hands over each expert matmul's input and selected-expert ids, and the
ffn_moe_weights* routing-weight nodes of the layer (the last one before the layer's expert matmuls is taken: the
weights that scale the expert outputs). For every token t routed to expert e with weight w:
    H_e += (w x_t)(w x_t)^T
as the Kimi adapter builds its expert Hessians (engine.hessian on (x, w)). Experts that read the same input tensor
share one Hessian: gate + up (separate or fused ffn_gate_up_exps) on the layer input, down on the activated hidden.
Observing a layer's nodes keeps ggml from fusing them, so the layer after one that is captured in another pass can
route a few near-tie tokens differently (measured: 0.04% of the routed slots); a layer is bit-identical across runs
that capture the same layers together.

Accumulators are fp32 [E, K, K] on the GPU that holds the activation (a dense Gram is fp64, see grams.Grams): a
layer of E=256, K=2048 / 512 takes 256 x (2048^2 + 512^2) x 4 B = 4.6 GB per split, so --layers-per-pass bounds
the layers accumulated in one forward pass over the tokens (the model is loaded once; one pass per batch of layers).

Output, one directory per split and layer (a layer whose meta.json exists in every split is skipped on a rerun):
    <out>/<split>/layer-<L>/<group>.tri.f32   float32 [E, K(K+1)/2]: per expert, the packed upper triangle in
                                              row-major order (grams.unpack_tri layout)
    <out>/<split>/layer-<L>/counts.npy        int64 [E] routed rows per expert
    <out>/<split>/layer-<L>/meta.json         written last: groups -> weights, K, experts
Refine with models.moe.

    python -m ggufrefine.capture.moe --tokens corpus/train.tokens.npy --test-tokens corpus/test.tokens.npy \\
        --out moe-grams --layers-per-pass 2 \\
        -- -m model-BF16-00001-of-00002.gguf -c 65536 -b 8192 -ub 8192 -np 8 --kv-unified -fa on -ngl 99
"""
import argparse
import ctypes
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .. import ggufio, paths
from .ggml import CB

MUL_MAT_ID, NODE = 1, 2                                 # op codes of the lc callback (patch 0012 adds NODE)
F32, I32 = 0, 26
EXPS = re.compile(r"blk\.(\d+)\.(ffn_(?:gate_up|gate|up|down)_exps)\.weight$")
WNODE = re.compile(r"ffn_moe_weights\w*-(\d+)$")


def cuda_view(t, dtype, shape):
    """torch view of a ggml tensor in CUDA memory, no copy; shape is ne reversed (outermost first) and the strides
    come from nb (the selected-expert ids are a view of the argsort, with the row stride of all n_expert columns)"""
    if t.device < 0:
        raise RuntimeError("input is not in CUDA memory: keep the layers on GPUs")
    nd = len(shape)

    class _V:
        __cuda_array_interface__ = {"shape": tuple(int(s) for s in shape), "data": (int(t.data), False), "version": 3,
                                    "typestr": {torch.float32: "<f4", torch.int32: "<i4"}[dtype],
                                    "strides": tuple(int(t.nb[nd - 1 - i]) for i in range(nd))}
    return torch.as_tensor(_V(), device=torch.device("cuda", t.device))


def model_experts(llama_args):
    """-> {layer: n_expert} from the -m GGUF's expert tensors, MTP layers (blk.N.nextn.*) left out: a decode does not
    run them"""
    m = llama_args[llama_args.index("-m") + 1] if "-m" in llama_args else llama_args[llama_args.index("--model") + 1]
    g = ggufio.SplitGguf(m)
    mtp = {int(n.split(".")[1]) for n in g.info if re.match(r"blk\.\d+\.nextn\.", n)}
    out = {}
    for n, ti in g.info.items():
        x = EXPS.match(n)
        if x and int(x.group(1)) not in mtp:
            out[int(x.group(1))] = ti.n_experts
    g.close()
    return out


def model_loop(llama_args):
    """-> cache slot -> physical layer, for a looped model (ARCH.loop.start / end keys, e.g. inkling2_loop); None
    otherwise. The 2nd and later passes over the loop core run the same blk.N expert weights, but the graph names
    their routing-weight nodes by cache slot (n_layer and up): map the slots back so each pass adds to its layer's
    Hessian with its own routing weights"""
    import gguf
    m = llama_args[llama_args.index("-m") + 1] if "-m" in llama_args else llama_args[llama_args.index("--model") + 1]
    r = gguf.GGUFReader(m)
    def kv(k):
        f = r.fields.get(k)
        return None if f is None else f.contents()
    arch = kv("general.architecture")
    s, e, n = kv(f"{arch}.loop.start"), kv(f"{arch}.loop.end"), kv(f"{arch}.block_count")
    if s is None or e is None:
        return None
    s, e, n = int(s), int(e), int(n)
    return lambda L: L if L < n else s + (L - n) % (e - s)


class MoeCapture:
    """mc = MoeCapture(llama_args, n_expert); mc.start(layers, split); mc.decode(tokens); mc.write(out, meta)"""

    def __init__(self, args, n_expert, phys=None):
        self.phys = phys or (lambda L: L)      # routing-weight node slot -> physical layer (looped models)
        lib = ctypes.CDLL(str(paths.LLAMA_BIN / "libllama-capture.so"), mode=ctypes.RTLD_GLOBAL)
        lib.lc_open.restype = ctypes.c_void_p
        lib.lc_open.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), CB, ctypes.c_void_p]
        lib.lc_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
        lib.lc_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32]
        lib.lc_close.argtypes = [ctypes.c_void_p]
        self.lib, self.E = lib, n_expert
        self.layers, self.split, self.err = set(), "train", None
        self.w = {}            # layer -> routing weights [n_tok, n_used] of the current ubatch
        self.inp = {}          # (layer, input data pointer, shape) -> group key, current ubatch
        self.seen = set()      # expert weights run in the current ubatch
        self.G = {}            # (layer, group) -> fp32 [E, K, K]
        self.members = {}      # (layer, group) -> [weights]
        self.cnt = {}          # layer -> int64 [E] routed rows
        self.counter = {}      # layer -> the group that counts them
        self.gemm_s = 0.0
        self._cb = CB(self._on)
        argv = [b"llama-capture"] + [a.encode() for a in args]
        self.h = lib.lc_open(len(argv), (ctypes.c_char_p * len(argv))(*argv), self._cb, None)
        if not self.h:
            raise RuntimeError("lc_open failed (see the llama.cpp log above)")
        info = (ctypes.c_int32 * 6)()
        lib.lc_info(self.h, info)
        self.n_ctx, self.n_batch, self.n_ubatch, self.n_seq_max = list(info)[:4]

    def start(self, layers, split):
        self.layers, self.split = set(layers), split
        self.w, self.inp, self.G, self.members, self.cnt, self.counter = {}, {}, {}, {}, {}, {}
        self.seen = set()

    def _want(self, name, op):
        m = (WNODE if op == NODE else EXPS).match(name)
        return (op in (NODE, MUL_MAT_ID)) and bool(m) and self.phys(int(m.group(1))) in self.layers

    def _on(self, user, name, op, ask, x, ids):
        try:
            name = name.decode()
            if ask:
                return int(self._want(name, op))
            xt = x.contents
            if op == NODE:                                          # [1, n_used, n_tok] or [n_used, n_tok]
                L = self.phys(int(WNODE.match(name).group(1)))
                if xt.type != F32:
                    raise RuntimeError(f"{name}: routing weights of ggml type {xt.type}, expected f32")
                v = (cuda_view(xt, torch.float32, (xt.ne[2], xt.ne[1], 1))[..., 0] if xt.ne[0] == 1
                     else cuda_view(xt, torch.float32, (xt.ne[1], xt.ne[0])))
                self.w[L] = v.clone()                               # ggml reuses the buffer after we return
                return 1
            m = EXPS.match(name)
            L, role = int(m.group(1)), m.group(2)
            it = ids.contents
            if it.type != I32 or xt.type != F32:
                raise RuntimeError(f"{name}: ids type {it.type}, input type {xt.type} (expected i32 / f32)")
            n_used, n_tok, K = it.ne[0], it.ne[1], xt.ne[0]
            if name in self.seen:                                   # every weight runs once per ubatch
                self.seen.clear()
                self.inp.clear()
            self.seen.add(name)
            key = (L, xt.node, xt.data, K, xt.ne[1])               # the node: names repeat and addresses are reused
            g = self.inp.get(key) if role != "ffn_down_exps" else None
            if g is not None and g != "ffn_down_exps":
                if name not in self.members[(L, g)]:
                    self.members[(L, g)].append(name)               # gate and up read the same input: one Hessian
                return 1
            g = role
            self.inp[key] = g
            self.members.setdefault((L, g), [name])
            W = self.w.get(L)
            if W is None or tuple(W.shape) != (n_tok, n_used):
                raise RuntimeError(f"{name}: routing weights {None if W is None else tuple(W.shape)}, "
                                   f"ids [{n_tok}, {n_used}] (no ffn_moe_weights node of layer {L} before it?)")
            I = cuda_view(it, torch.int32, (n_tok, n_used)).long()
            X = cuda_view(xt, torch.float32, (n_tok, xt.ne[1], K))  # ne1 = 1 (broadcast to every slot) or n_used
            if X.shape[1] == 1:
                X = X.expand(n_tok, n_used, K)
            t0 = time.perf_counter()
            self._acc(L, g, X.reshape(-1, K), I.reshape(-1), W.reshape(-1))
            torch.cuda.synchronize(X.device)
            self.gemm_s += time.perf_counter() - t0
            return 1
        except Exception as e:                                     # an exception cannot cross the C frame
            if self.err is None:
                self.err = e
            return 0

    def _acc(self, L, g, X, ids, w):
        """X [P, K] (one row per token-slot pair), ids [P] expert, w [P] routing weight"""
        K = X.shape[1]
        G = self.G.get((L, g))
        if G is None:
            G = self.G[(L, g)] = torch.zeros(self.E, K, K, dtype=torch.float32, device=X.device)
        counts = torch.bincount(ids, minlength=self.E)
        if self.counter.setdefault(L, g) == g:                     # one group per layer counts the routed rows
            self.cnt[L] = self.cnt.get(L, 0) + counts
        Xs = (X * w[:, None]).index_select(0, torch.argsort(ids))
        s = 0
        for e, b in enumerate(torch.cumsum(counts, 0).tolist()):
            if b > s:
                G[e].addmm_(Xs[s:b].T, Xs[s:b])
            s = b

    def decode(self, tokens):
        tokens = np.ascontiguousarray(tokens, np.int32)
        rc = self.lib.lc_decode(self.h, tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), *tokens.shape)
        if self.err is not None:
            raise self.err
        if rc != 0:
            raise RuntimeError(f"lc_decode returned {rc}")

    def write(self, out, meta):
        for L in sorted(self.layers):
            d = Path(out) / self.split / f"layer-{L}"
            d.mkdir(parents=True, exist_ok=True)
            groups = {}
            for (l, g), G in sorted(self.G.items()):
                if l != L:
                    continue
                names = self.members[(l, g)]
                roles = sorted(EXPS.match(n).group(2) for n in names)
                key = "ffn_gate_up_exps" if roles == ["ffn_gate_exps", "ffn_up_exps"] else g
                K = G.shape[1]
                iu = torch.triu_indices(K, K, device=G.device)
                with open(d / f"{key}.tri.f32.tmp", "wb") as fh:
                    for e in range(self.E):
                        fh.write(G[e][iu[0], iu[1]].cpu().numpy().tobytes())
                (d / f"{key}.tri.f32.tmp").rename(d / f"{key}.tri.f32")
                groups[key] = {"weights": names, "K": K, "experts": self.E}
            if not groups:
                raise RuntimeError(f"layer {L}: no expert matmul captured")
            np.save(d / "counts.npy", self.cnt[L].cpu().numpy())
            with open(d / "meta.json.tmp", "w") as fh:
                json.dump({"layer": L, "split": self.split, "groups": groups, **meta}, fh, indent=1)
            (d / "meta.json.tmp").rename(d / "meta.json")
        self.G = {}
        torch.cuda.empty_cache()

    def close(self):
        if self.h:
            self.lib.lc_close(self.h)
            self.h = None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    llama = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True, type=Path, help="int32 [n_seq, n_ctx] train sequences")
    ap.add_argument("--test-tokens", type=Path, default=None, help="held-out sequences: split 'test' (the refine "
                    "driver's test-nmse); without it the adapter reports train error as test")
    ap.add_argument("--seqs", default=None, help="slice of the train sequences, e.g. 0:120")
    ap.add_argument("--layers", default="", help="e.g. 0-39 (default: every layer with routed experts)")
    ap.add_argument("--layers-per-pass", type=int, default=2, help="layers accumulated per forward pass (VRAM: about "
                    "E x sum(K^2) x 4 B per layer and split)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if not llama:
        ap.error("give the llama.cpp arguments after --")
    nexp = model_experts(llama)
    if not nexp or len(set(nexp.values())) != 1:
        raise SystemExit(f"no routed experts, or layers with different expert counts: {sorted(set(nexp.values()))}")
    layers = sorted(nexp)
    if a.layers:
        lo, hi = map(int, a.layers.split("-"))
        layers = [L for L in layers if lo <= L <= hi]
    splits = [("train", a.tokens)] + ([("test", a.test_tokens)] if a.test_tokens else [])
    todo = [L for L in layers if not all((a.out / s / f"layer-{L}" / "meta.json").exists() for s, _ in splits)]
    print(f"[{time.strftime('%H:%M:%S')}] {len(layers)} MoE layers, {len(layers) - len(todo)} already captured, "
          f"{len(todo)} to do, {a.layers_per_pass} per pass", flush=True)
    if not todo:
        return 0
    phys = model_loop(llama)
    if phys:
        print(f"[{time.strftime('%H:%M:%S')}] looped model: the passes over the loop core add to the same layers", flush=True)
    mc = MoeCapture(llama, next(iter(nexp.values())), phys)
    t0 = time.time()
    for i in range(0, len(todo), a.layers_per_pass):
        batch = todo[i:i + a.layers_per_pass]
        for split, path in splits:
            toks = np.load(path)
            s0, s1 = (0, toks.shape[0]) if a.seqs is None or split != "train" else map(int, a.seqs.split(":"))
            toks = toks[s0:s1]
            mc.start(batch, split)
            tp = time.time()
            for j in range(0, toks.shape[0], mc.n_seq_max):
                mc.decode(toks[j:j + mc.n_seq_max])
                done = min(j + mc.n_seq_max, toks.shape[0])
                print(f"[{time.strftime('%H:%M:%S')}] layers {batch[0]}-{batch[-1]} {split} {done}/{toks.shape[0]} "
                      f"sequences, {done * toks.shape[1] / (time.time() - tp):.0f} tok/s, gemm {mc.gemm_s:.0f}s", flush=True)
            mc.write(a.out, {"tokens_file": str(path.resolve()), "seqs": [int(s0), int(s1)], "n_ctx": int(toks.shape[1]),
                             "capture": "llama.cpp graph (ggufrefine.capture.moe)", "llama_args": llama,
                             "saved": time.strftime("%Y-%m-%d %H:%M:%S")})
        el = time.time() - t0
        n = min(i + a.layers_per_pass, len(todo))
        print(f"[{time.strftime('%H:%M:%S')}] layers {batch[0]}-{batch[-1]} written ({n}/{len(todo)}, "
              f"{el / 60:.1f} min, eta {el / n * (len(todo) - n) / 60:.1f} min)", flush=True)
    mc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
