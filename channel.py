"""AWGN, flat Rayleigh block fading and time-varying SNR traces."""
import numpy as np


def ebn0_db(esn0_db, bits_per_symbol, code_rate):
    """Eb/N0 = Es/N0 - 10 log10(bits_per_symbol * code_rate)."""
    return esn0_db - 10 * np.log10(bits_per_symbol * code_rate)


def apply(tx, snr_db, channel, rng):
    """tx (B,N) symbols with unit energy; snr_db scalar or (B,) Es/N0.
    Returns rx, N0 (B,1), h (B,1). Rayleigh: one fading gain per frame, CN(0,1)."""
    B, N = tx.shape
    n0 = (10.0 ** (-np.asarray(snr_db, dtype=float) / 10)).reshape(-1, 1) * np.ones((B, 1))
    if channel == 'awgn':
        h = np.ones((B, 1), complex)
    elif channel == 'rayleigh':
        h = (rng.normal(size=(B, 1)) + 1j * rng.normal(size=(B, 1))) / np.sqrt(2)
    else:
        raise ValueError(channel)
    z = (rng.normal(size=(B, N)) + 1j * rng.normal(size=(B, N))) * np.sqrt(n0 / 2)
    return h * tx + z, n0, h


def snr_trace(kind, n, mean_db, rng, sigma_db=4.0, rho=0.95):
    """Time-varying mean SNR (dB) per frame.
    shadowing : AR(1) correlated log-normal shadowing, std sigma_db  (body movement)
    walk      : slow sinusoid + random walk (patient walking away and back)
    combined  : same as shadowing; Rayleigh block fading is added by the link."""
    if kind in ('shadowing', 'combined'):
        x = np.zeros(n)
        x[0] = rng.normal(0, sigma_db)
        e = rng.normal(0, sigma_db, n)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + np.sqrt(1 - rho ** 2) * e[i]
        return mean_db + x
    if kind == 'walk':
        t = np.arange(n)
        w = np.zeros(n)                       # mean-reverting random walk
        for i in range(1, n):
            w[i] = 0.995 * w[i - 1] + rng.normal(0, 0.4)
        return mean_db + 6 * np.sin(2 * np.pi * 2 * t / n) + w
    raise ValueError(kind)
