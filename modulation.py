"""Gray-mapped BPSK/QPSK/16-QAM/64-QAM with max-log soft demapping.
Unit average symbol energy. LLR convention: positive LLR  ->  bit 0."""
import numpy as np

BPS = {'BPSK': 1, 'QPSK': 2, '16QAM': 4, '64QAM': 6}   # bits per symbol


def _build(k):
    """Return (labels, points): bit label of every constellation point."""
    M = 2 ** k
    labels = ((np.arange(M)[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)
    if k == 1:
        return labels, np.where(labels[:, 0] == 0, 1.0, -1.0).astype(complex)
    h = k // 2                                    # bits per axis
    levels = np.arange(-(2 ** h) + 1, 2 ** h, 2)  # e.g. -3,-1,1,3

    def axis(bits):                               # Gray code -> level
        g = bits.astype(int) @ (1 << np.arange(h - 1, -1, -1))
        b, s = g.copy(), g >> 1
        while s.any():
            b ^= s
            s >>= 1
        return levels[b]
    pts = axis(labels[:, :h]) + 1j * axis(labels[:, h:])
    return labels, pts / np.sqrt(np.mean(np.abs(pts) ** 2))


_TABLE = {k: _build(k) for k in (1, 2, 4, 6)}


def modulate(bits, mod):
    """bits (B, nbits) -> complex symbols (B, nbits/k)."""
    k = BPS[mod]
    bits = np.asarray(bits, dtype=np.uint8)
    idx = bits.reshape(bits.shape[0], -1, k) @ (1 << np.arange(k - 1, -1, -1))
    return _TABLE[k][1][idx]


def demap_llr(rx, noise_var, mod, h=None):
    """Max-log LLRs. rx (B,N); noise_var (B,1) or scalar = N0 of the complex noise.
    h (B,1): flat-fading gain; the receiver equalises with y/h (perfect CSI)."""
    k = BPS[mod]
    labels, pts = _TABLE[k]
    y = np.asarray(rx, dtype=complex)
    nv = np.asarray(noise_var, dtype=float)
    if h is not None:
        y = y / h
        nv = nv / np.abs(h) ** 2
    d = np.abs(y[..., None] - pts) ** 2                      # (B,N,M)
    out = []
    for j in range(k):
        d0 = d[..., labels[:, j] == 0].min(-1)
        d1 = d[..., labels[:, j] == 1].min(-1)
        out.append((d1 - d0) / nv)
    return np.stack(out, -1).reshape(y.shape[0], -1)
