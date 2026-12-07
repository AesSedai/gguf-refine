"""Field-level unpack/pack for the scalar ggml types: one integer level per weight, scaled per sub-block.

Every type here dequantizes as   w = mult[sub-block] * LV[k] + off[sub-block]   with k the weight's stored bit field
(read as an unsigned integer) and LV the type's level table. mult and off are computed from the block's scale fields
with the same float32 operations, in the same order, as gguf-py's dequantize_blocks, so the reconstruction is
bit-identical to gguf-py (off is the negated min product for the K types with mins: x - y == x + (-y) in IEEE).

  type     block  bytes  sub  LV[k]                 mult                    off
  Q4_0      32     18    32   k - 8                 d                       0
  Q4_1      32     20    32   k                     d                       m
  Q5_0      32     22    32   k - 16                d                       0
  Q5_1      32     24    32   k                     d                       m
  Q8_0      32     34    32   int8(k)               d                       0
  IQ4_NL    32     18    32   kvalues_iq4nl[k]      d                       0
  MXFP4     32     17    32   kvalues_mxfp4[k]      e8m0_half(e)            0
  NVFP4     64     36    16   kvalues_mxfp4[k]      ue4m3(s)                0
  Q2_0      64     18    64   k - 1                 d                       0
  Q1_0     128     18   128   2k - 1                d                       0
  Q2_K     256     84    16   k                     d * (sc & 15)           -(dmin * (sc >> 4))
  Q3_K     256    110    16   k - 4 (k = q2 | h<<2) d * (sc6 - 32)          0
  Q4_K     256    144    32   k                     d * sc6                 -(dmin * m6)
  Q5_K     256    176    32   k                     d * sc6                 -(dmin * m6)
  Q6_K     256    210    16   k - 32                d * int8(sc)            0
  IQ4_XS   256    136    32   kvalues_iq4nl[k]      d * (ls6 - 32)          0

Types with 32 / 64 / 128-weight blocks are handled as superblocks of 8 / 4 / 2 consecutive blocks (256 weights), so
every type has QK = 256 weights per unit and SPEC[t]["nbytes"] is the byte size of 256 weights. Every unit is decoded
on its own and the blocks of a matrix are contiguous, so such a matrix only needs K % block == 0 and
rows * K % 256 == 0 (a unit may span two rows: Nemotron's experts, K = 2688 / 1856); the K types need K % 256 == 0.

The position of every bit of every weight's k is a table (BITMAP), so unpack and pack are two gathers and need no
per-type code: pack copies the input bytes and rewrites only the bits that hold k, so the scale fields are carried
over byte for byte. Fields: k [n, 256] uint16, ms [n, nsub, 2] float32 (mult, off), raw [n, nbytes] uint8.
"""
import numpy as np

from .. import paths  # noqa: F401  (puts the native gguf-py first on sys.path)
from gguf.quants import IQ4_NL as _IQ4NL, MXFP4 as _MXFP4, NVFP4 as _NVFP4  # noqa: E402

QK = 256
KV_IQ4NL = np.array(_IQ4NL.kvalues, np.float32)
KV_MXFP4 = np.array(_MXFP4.kvalues, np.float32)

# block = weights per ggml block, bs = its bytes, sub = weights per (mult, off), nbits = bits of k
_BASE = {
    "Q4_0": dict(block=32, bs=18, sub=32, nbits=4, levels=np.arange(16, dtype=np.float32) - 8),
    "Q4_1": dict(block=32, bs=20, sub=32, nbits=4, levels=np.arange(16, dtype=np.float32)),
    "Q5_0": dict(block=32, bs=22, sub=32, nbits=5, levels=np.arange(32, dtype=np.float32) - 16),
    "Q5_1": dict(block=32, bs=24, sub=32, nbits=5, levels=np.arange(32, dtype=np.float32)),
    "Q8_0": dict(block=32, bs=34, sub=32, nbits=8, levels=np.arange(256).astype(np.uint8).view(np.int8).astype(np.float32)),
    "IQ4_NL": dict(block=32, bs=18, sub=32, nbits=4, levels=KV_IQ4NL),
    "MXFP4": dict(block=32, bs=17, sub=32, nbits=4, levels=KV_MXFP4),
    "NVFP4": dict(block=64, bs=36, sub=16, nbits=4, levels=KV_MXFP4),
    "Q2_0": dict(block=64, bs=18, sub=64, nbits=2, levels=np.arange(4, dtype=np.float32) - 1),
    "Q1_0": dict(block=128, bs=18, sub=128, nbits=1, levels=np.array([-1, 1], np.float32)),
    "Q2_K": dict(block=256, bs=84, sub=16, nbits=2, levels=np.arange(4, dtype=np.float32)),
    "Q3_K": dict(block=256, bs=110, sub=16, nbits=3, levels=np.arange(8, dtype=np.float32) - 4),
    "Q4_K": dict(block=256, bs=144, sub=32, nbits=4, levels=np.arange(16, dtype=np.float32)),
    "Q5_K": dict(block=256, bs=176, sub=32, nbits=5, levels=np.arange(32, dtype=np.float32)),
    "Q6_K": dict(block=256, bs=210, sub=16, nbits=6, levels=np.arange(64, dtype=np.float32) - 32),
    "IQ4_XS": dict(block=256, bs=136, sub=32, nbits=4, levels=KV_IQ4NL),
}
SCALAR = tuple(_BASE)


def _nib32(base):
    """32-weight block, nibble-packed: weight i in byte base + i % 16 at bit 4 * (i // 16)"""
    i = np.arange(32)
    return [(i, base + i % 16, 4 * (i // 16) + b) for b in range(4)]


def _block_bits(t):
    """[(weights, byte, bit)] per bit of k (list index = bit of k), for one ggml block"""
    if t in ("Q4_0", "IQ4_NL"):
        return _nib32(2)
    if t == "MXFP4":
        return _nib32(1)
    if t == "Q4_1":
        return _nib32(4)
    if t == "NVFP4":                                                           # 4 x 16 weights: w = 16s + m: byte 4 + 8s + m % 8 >> 4(m // 8)
        i = np.arange(64)
        s_, m_ = i // 16, i % 16
        return [(i, 4 + 8 * s_ + m_ % 8, 4 * (m_ // 8) + b) for b in range(4)]
    if t == "Q2_0":                                                            # weight i: byte 2 + i // 4 >> 2(i % 4)
        i = np.arange(64)
        return [(i, 2 + i // 4, 2 * (i % 4) + b) for b in range(2)]
    if t == "Q1_0":                                                            # weight i: byte 2 + i // 8, bit i % 8
        i = np.arange(128)
        return [(i, 2 + i // 8, i % 8)]
    if t in ("Q5_0", "Q5_1"):
        o = 2 if t == "Q5_0" else 4                                             # qh u32 LE after d (and m)
        i = np.arange(32)
        return _nib32(o + 4) + [(i, o + i // 8, i % 8)]
    if t == "Q8_0":
        i = np.arange(32)
        return [(i, 2 + i, np.full(32, b)) for b in range(8)]
    w = np.arange(256)
    if t in ("Q2_K", "Q3_K"):                                                  # w = 128h + 32s + l: qs[32h + l] >> 2s
        h, s, l = w // 128, (w // 32) % 4, w % 32
        qs = 16 if t == "Q2_K" else 32
        bits = [(w, qs + 32 * h + l, 2 * s + b) for b in range(2)]
        if t == "Q3_K":                                                        # hmask[w % 32] bit w // 32
            bits.append((w, w % 32, w // 32))
        return bits
    if t in ("Q4_K", "Q5_K"):                                                  # w = 64j + 32s + l: qs[32j + l] >> 4s
        j, s, l = w // 64, (w // 32) % 2, w % 32
        qs = 16 if t == "Q4_K" else 48
        bits = [(w, qs + 32 * j + l, 4 * s + b) for b in range(4)]
        if t == "Q5_K":                                                        # qh[w % 32] bit w // 32
            bits.append((w, 16 + w % 32, w // 32))
        return bits
    if t == "Q6_K":                                                            # ql: w = 128a + 64s + m: ql[64a + m] >> 4s
        a, s4, m = w // 128, (w // 64) % 2, w % 64
        s2, l = (w // 32) % 4, w % 32                                          # qh: w = 128a + 32s + l: qh[32a + l] >> 2s
        return [(w, 64 * a + m, 4 * s4 + b) for b in range(4)] + [(w, 128 + 32 * a + l, 2 * s2 + b) for b in range(2)]
    if t == "IQ4_XS":                                                          # w = 32j + 16s + m: qs[16j + m] >> 4s
        j, s, m = w // 32, (w // 16) % 2, w % 16
        return [(w, 8 + 16 * j + m, 4 * s + b) for b in range(4)]
    raise KeyError(t)


def _bitmap(t):
    """-> BYTE, BIT [256, nbits] (positions inside the 256-weight unit), QMASK [nbytes] u8 (bits that hold k),
    and the inverse SRC_W, SRC_B [nqbytes, 8] (weight / k-bit feeding each bit of each k-holding byte, -1 none), QB"""
    b = _BASE[t]
    per = QK // b["block"]
    nbytes = per * b["bs"]
    BYTE = np.empty((QK, b["nbits"]), np.int64)
    BIT = np.empty((QK, b["nbits"]), np.int64)
    for kb, (wi, by, bi) in enumerate(_block_bits(t)):
        wi, by, bi = np.broadcast_arrays(wi, by, bi)
        for blk in range(per):
            BYTE[blk * b["block"] + wi, kb] = blk * b["bs"] + by
            BIT[blk * b["block"] + wi, kb] = bi
    assert BIT.min() >= 0 and BIT.max() < 8 and BYTE.max() < nbytes, t
    occ = np.zeros((nbytes, 8), np.int64) - 1                                  # each (byte, bit) used at most once
    occ_b = np.zeros((nbytes, 8), np.int64) - 1
    for w in range(QK):
        for kb in range(b["nbits"]):
            assert occ[BYTE[w, kb], BIT[w, kb]] == -1, (t, w, kb)
            occ[BYTE[w, kb], BIT[w, kb]] = w
            occ_b[BYTE[w, kb], BIT[w, kb]] = kb
    QB = np.flatnonzero((occ >= 0).any(1))
    QMASK = np.zeros(nbytes, np.uint8)
    for p in QB:
        QMASK[p] = sum(1 << j for j in range(8) if occ[p, j] >= 0)
    return dict(BYTE=BYTE, BIT=BIT, QMASK=QMASK, QB=QB, SRC_W=occ[QB], SRC_B=occ_b[QB], nbytes=nbytes)


SPEC = {}
for _t, _b in _BASE.items():
    _m = _bitmap(_t)
    SPEC[_t] = dict(nbytes=_m["nbytes"], gsize=1, ngroups=QK, nsub=QK // _b["sub"], sub=_b["sub"], scalar=True,
                    block=_b["block"], bs=_b["bs"], nbits=_b["nbits"], levels=_b["levels"], map=_m)
    assert len(_b["levels"]) == 1 << _b["nbits"], _t


def levels(t):
    return SPEC[t]["levels"]


def _f16(b):
    return np.ascontiguousarray(b).view(np.float16).astype(np.float32)


def _scales_k(sc):
    """Q4_K / Q5_K 12-byte scales [n, 12] -> sc, m [n, 8] (gguf-py Q4_K.get_scale_min)"""
    n = sc.shape[0]
    s = sc.reshape(n, 3, 4)
    d, m, md = s[:, 0], s[:, 1], s[:, 2]
    scv = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], axis=-1)
    mnv = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=-1)
    return scv, mnv


def _mult_off(t, raw):
    """raw [n, nbytes] -> mult, off [n, nsub] float32, with gguf-py's operations"""
    b = _BASE[t]
    n = raw.shape[0]
    zero = None
    if b["block"] < QK:
        per = QK // b["block"]
        blk = raw.reshape(n * per, b["bs"])
        if t == "MXFP4":
            mult = _MXFP4.e8m0_to_fp32_half(blk[:, :1].copy()).reshape(n, per)
        elif t == "NVFP4":
            mult = _NVFP4.ue4m3_to_fp32(blk[:, :4].copy()).astype(np.float32).reshape(n, QK // b["sub"])
        else:
            mult = _f16(blk[:, :2]).reshape(n, per)
        off = _f16(blk[:, 2:4]).reshape(n, per) if t in ("Q4_1", "Q5_1") else zero
    elif t == "Q2_K":
        sc = raw[:, :16]
        d, dmin = _f16(raw[:, 80:82]), _f16(raw[:, 82:84])
        mult = d * (sc & 0xF).astype(np.float32)
        off = -(dmin * (sc >> 4).astype(np.float32))
    elif t == "Q3_K":
        s = raw[:, 96:108]
        d = _f16(raw[:, 108:110])
        lo = (s[:, :8].reshape(n, 1, 8) >> np.array([0, 4], np.uint8).reshape(1, 2, 1)).reshape(n, 16)
        hi = (s[:, 8:12].reshape(n, 1, 4) >> np.array([0, 2, 4, 6], np.uint8).reshape(1, 4, 1)).reshape(n, 16)
        sc = ((lo & 0x0F) | ((hi & 0x03) << 4)).astype(np.int8) - np.int8(32)
        mult = d * sc.astype(np.float32)
        off = zero
    elif t in ("Q4_K", "Q5_K"):
        d, dmin = _f16(raw[:, 0:2]), _f16(raw[:, 2:4])
        sc, mn = _scales_k(raw[:, 4:16])
        mult = d * sc.astype(np.float32)
        off = -(dmin * mn.astype(np.float32))
    elif t == "Q6_K":
        sc = raw[:, 192:208].view(np.int8).astype(np.float32)
        mult = _f16(raw[:, 208:210]) * sc
        off = zero
    elif t == "IQ4_XS":
        d = _f16(raw[:, 0:2])
        sh = np.ascontiguousarray(raw[:, 2:4]).view(np.uint16)                   # [n, 1]
        sl = (raw[:, 4:8].reshape(n, 4, 1) >> np.array([0, 4], np.uint8).reshape(1, 1, 2)).reshape(n, 8) & 0x0F
        hi = ((sh.reshape(n, 1) >> (2 * np.arange(8, dtype=np.uint16))).astype(np.uint8) & 0x03)
        ls = (sl | (hi << 4)).astype(np.int8) - np.int8(32)
        mult = d * ls.astype(np.float32)
        off = zero
    else:
        raise KeyError(t)
    mult = np.ascontiguousarray(mult, np.float32)
    off = np.zeros_like(mult) if off is None else np.ascontiguousarray(off, np.float32)
    return mult, off


def unpack(t, raw):
    s = SPEC[t]
    m = s["map"]
    assert raw.shape[1] == s["nbytes"], (t, raw.shape)
    k = np.zeros((raw.shape[0], QK), np.uint16)
    for kb in range(s["nbits"]):
        k |= (((raw[:, m["BYTE"][:, kb]] >> m["BIT"][:, kb].astype(np.uint8)) & 1).astype(np.uint16) << kb)
    mult, off = _mult_off(t, raw)
    return dict(k=k, ms=np.stack([mult, off], -1), raw=np.ascontiguousarray(raw))


def pack(t, f, chunk=8192):
    """f["raw"] with the k bits replaced by f["k"]"""
    s = SPEC[t]
    m = s["map"]
    k = np.asarray(f["k"])
    assert k.max(initial=0) < (1 << s["nbits"]), f"{t}: level index >= {1 << s['nbits']}"
    out = np.array(f["raw"], np.uint8, copy=True)
    qb, sw, sb = m["QB"], m["SRC_W"], m["SRC_B"]
    valid = sw >= 0
    swc, sbc = np.where(valid, sw, 0), np.where(valid, sb, 0).astype(np.uint16)
    wbit = (valid.astype(np.uint16) << np.arange(8, dtype=np.uint16))         # [nqb, 8]
    for i in range(0, k.shape[0], chunk):
        kk = k[i:i + chunk].astype(np.uint16)
        bits = (kk[:, swc] >> sbc) & 1                                         # [c, nqb, 8]
        newb = (bits * wbit).sum(-1).astype(np.uint8)
        out[i:i + chunk, qb] = (out[i:i + chunk, qb] & ~m["QMASK"][qb]) | newb
    return out


def dequant(t, f):
    s = SPEC[t]
    n = f["k"].shape[0]
    mult = np.repeat(f["ms"][..., 0], s["sub"], axis=1)
    off = np.repeat(f["ms"][..., 1], s["sub"], axis=1)
    return (mult * s["levels"][f["k"].astype(np.int64)]) + off


def fixed_equal(t, a, b):
    """True when two packed arrays [n, nbytes] agree on every bit that does not hold k (scales, mins, d)"""
    keep = ~SPEC[t]["map"]["QMASK"]
    return np.array_equal(np.asarray(a) & keep, np.asarray(b) & keep)
