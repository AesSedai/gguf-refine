"""Triton kernel for the scalar types (quant.scalar: Q4_0 .. Q8_0, Q1_0, Q2_0, Q2_K .. Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4).

Same launch structure as kernels.free_sign: one launch walks one block of NB = BSZ columns of the per-sweep
permutation for all rows of all E problems, keeping the in-block gradient exact, and the caller applies the deferred
update for all K columns as one GEMM (engine.FastRefiner). An item is ONE weight column j; with the scales fixed its
candidates are the type's levels u_k = mult * LV[k] + off (mult, off of the weight's sub-block). With a = Hf[j, j]
and g the current gradient at j, moving v -> u changes the objective by exactly

    delta(u) = a (u - v)^2 - 2 (u - v) g

(the direct form: no cancellation against v A v), evaluated for every level; the lowest delta wins (lowest index on
ties) and is taken when delta < -(margin + GATE_ARITH) * (a d^2 + 2 |d g|), i.e. when it is a decrease beyond the
fp32 rounding of delta itself. That bound is the fp32 accept gate of the IQ kernels (kernels.common._gate) for a
1-wide item, so these types are always gated. Candidates are computed with fp contraction disabled
(enable_fp_fusion=False), so a stored value is bit-identical to the gguf-py dequantization of its code.

REJ counts moves with delta < 0 that the gate refused (bit 16+: of those, the ones that would have changed the code).
"""
import triton
import triton.language as tl

from .common import GATE_ARITH


@triton.jit
def _scalar_block_kernel(Q, GB, D, HCC, MS, CODE, ACC, REJ, ACT, GRP, LV,
                         Rt, K, NSB, Rm, NMAT, margin,
                         NB: tl.constexpr, BSZ: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr, CH: tl.constexpr,
                         NL: tl.constexpr, SUB: tl.constexpr):
    pid = tl.program_id(0)
    e = tl.program_id(1).to(tl.int64)
    rows = pid * BR + tl.arange(0, BR)
    rm = rows < Rt
    rows64 = rows.to(tl.int64)
    act = tl.load(ACT + e * NMAT + rows // Rm, mask=rm, other=0)
    live = rm & (act != 0)
    qrow = Q + e * Rt * K + rows64 * K
    gbrow = GB + e * Rt * BSZ + rows64 * BSZ
    drow = D + e * Rt * BSZ + rows64 * BSZ
    crow = CODE + e * Rt * K + rows64 * K
    msrow = MS + (e * Rt * NSB + rows64 * NSB) * 2
    hbase = HCC + e * BSZ * BSZ
    acc = tl.zeros([BR], dtype=tl.int32)
    rej = tl.zeros([BR], dtype=tl.int32)
    thr = margin                                                                         # margin + GATE_ARITH (host)
    for jl in range(NB):
        j = tl.load(GRP + jl)
        v = tl.load(qrow + j, mask=rm, other=0.0)                                         # [BR]
        gb = tl.load(gbrow + jl, mask=rm, other=0.0)
        a = tl.load(hbase + jl * BSZ + jl)
        sb = j // SUB
        m = tl.load(msrow + sb * 2, mask=rm, other=0.0)
        o = tl.load(msrow + sb * 2 + 1, mask=rm, other=0.0)
        best_v = tl.full([BR], float("inf"), tl.float32)
        best_i = tl.zeros([BR], dtype=tl.int32)
        for c0 in range(0, NL, BC):
            ci = c0 + tl.arange(0, BC)
            lv = tl.load(LV + ci, mask=ci < NL, other=0.0)
            u = m[:, None] * lv[None, :] + o[:, None]
            dd = u - v[:, None]
            S = a * dd * dd - 2.0 * dd * gb[:, None]
            S = tl.where(ci[None, :] < NL, S, float("inf"))
            tmin = tl.min(S, axis=1)
            targ = tl.min(tl.where(S == tmin[:, None], ci[None, :], NL), axis=1)
            upd = tmin < best_v
            best_v = tl.where(upd, tmin, best_v)
            best_i = tl.where(upd, targ, best_i)
        u = m * tl.load(LV + best_i) + o
        d = u - v
        scale = a * d * d + 2.0 * tl.abs(d * gb)
        ok = live & (best_v < -(thr * scale))
        rj = live & (best_v < 0.0) & (ok == 0)
        rej += rj.to(tl.int32) + 65536 * (rj & (d != 0.0)).to(tl.int32)
        d = tl.where(ok, d, 0.0)
        tl.store(qrow + j, u, mask=ok)
        tl.store(drow + jl, d, mask=rm)
        tl.store(crow + j, best_i, mask=ok)
        acc += ok.to(tl.int32)
        lo = jl + 1
        for c0 in range(0, BSZ, CH):
            if c0 + CH > lo:
                cc = c0 + tl.arange(0, CH)
                h = tl.load(hbase + jl * BSZ + cc)                                         # [CH]
                gp = gbrow[:, None] + cc[None, :]
                gt = tl.load(gp, mask=rm[:, None], other=0.0)
                gt = gt - d[:, None] * h[None, :]
                tl.store(gp, gt, mask=rm[:, None] & (cc[None, :] >= lo))
        tl.debug_barrier()
    old = tl.load(ACC + e * Rt + rows64, mask=rm, other=0)
    tl.store(ACC + e * Rt + rows64, old + acc, mask=rm)
    old = tl.load(REJ + e * Rt + rows64, mask=rm, other=0)
    tl.store(REJ + e * Rt + rows64, old + rej, mask=rm)


def launch_scalar_block(Q, GB, D, HCC, MS, CODE, ACC, REJ, ACT, GRP, LV, sub, Rm, cfg, margin=0.0):
    """Q [E, Rt, K], MS [E, Rt, K / sub, 2] (mult, off), CODE [E, Rt, K] int32, LV [NL] fp32 levels"""
    E, Rt, K = Q.shape
    NB = GRP.numel()
    BSZ = GB.shape[2]
    BR = cfg["BR"]
    NL = LV.numel()
    grid = (triton.cdiv(Rt, BR), E)
    _scalar_block_kernel[grid](Q, GB, D, HCC, MS, CODE, ACC, REJ, ACT, GRP, LV, Rt, K, MS.shape[2], Rm, ACT.shape[1],
                               float(margin) + float(getattr(GATE_ARITH, "value", GATE_ARITH)), NB=NB, BSZ=BSZ, BR=BR, BC=min(cfg["BC"], NL), CH=cfg["CH"], NL=NL,
                               SUB=sub, num_warps=cfg["warps"], num_stages=cfg.get("stages", 1),
                               enable_fp_fusion=False)
