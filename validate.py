"""Run FIRST. Checks every block against theory. Stops with an error if anything fails."""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import erfc
from config import SEED, RESULTS
from modulation import BPS, modulate, demap_llr, _TABLE
from channel import apply, ebn0_db
from coding import ConvCode, LDPCCode
from modes import run_link, get_code


def uncoded_ber(mod, esn0, channel, nbits, rng):
    """Uncoded BER; the bits are split into short frames (one fading gain per frame)."""
    k = BPS[mod]; fl = 24 // k * k; nf = max(nbits // fl, 1); errs = tot = 0
    for c0 in range(0, nf, 20000):                                   # chunks keep memory small
        nfc = min(20000, nf - c0)
        b = rng.integers(0, 2, (nfc, fl), dtype=np.uint8)
        rx, n0, h = apply(modulate(b, mod), esn0, channel, rng)
        errs += np.sum((demap_llr(rx, n0, mod, h) < 0) != b); tot += b.size
    return errs / tot


def qam_theory(mod, ebn0_lin):
    k = BPS[mod]; M = 2 ** k
    if k <= 2:
        return 0.5 * erfc(np.sqrt(ebn0_lin))
    return (4 / k) * (1 - 1 / np.sqrt(M)) * 0.5 * erfc(np.sqrt(3 * k * ebn0_lin / (2 * (M - 1))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); a = ap.parse_args()
    rng = np.random.default_rng(SEED); os.makedirs(RESULTS, exist_ok=True)
    nb = 300000 if a.quick else 2000000

    # 1. Gray property
    for k in (2, 4, 6):
        lab, pts = _TABLE[k]
        for i in range(len(pts)):
            d = np.abs(pts - pts[i]); d[i] = 9; near = np.flatnonzero(d < d.min() + 1e-9)
            assert all((lab[i] != lab[j]).sum() == 1 for j in near), 'Gray mapping broken'
        assert abs(np.mean(np.abs(pts) ** 2) - 1) < 1e-9
    print('PASS  Gray mapping and unit symbol energy')

    # 2. Uncoded AWGN BER vs theory
    fig, ax = plt.subplots(figsize=(7, 5)); ebs = np.arange(0, 15, 2)
    for mod, col in (('BPSK', 'tab:blue'), ('QPSK', 'tab:green'), ('16QAM', 'tab:orange'), ('64QAM', 'tab:red')):
        k = BPS[mod]; sim = []; th = []
        for eb in ebs:
            es = eb + 10 * np.log10(k); t = qam_theory(mod, 10 ** (eb / 10))
            s = uncoded_ber(mod, es, 'awgn', nb, rng)
            if t > 3e-4 and mod in ('BPSK', 'QPSK'): assert abs(s / t - 1) < 0.15, f'{mod} AWGN mismatch at {eb} dB: {s} vs {t}'
            if t > 3e-4 and mod in ('16QAM', '64QAM'): assert 0.75 < s / t < 1.3, f'{mod} AWGN mismatch at {eb} dB: {s} vs {t}'
            sim.append(max(s, 1e-7)); th.append(t)
        ax.semilogy(ebs, th, '-', color=col, label=f'{mod} theory'); ax.semilogy(ebs, sim, 'o', color=col, label=f'{mod} simulation')
    ax.set(xlabel='Eb/N0 (dB)', ylabel='Uncoded BER', ylim=(1e-6, 1), title='Uncoded BER over AWGN: simulation matches theory')
    ax.grid(True, which='both'); ax.legend(ncol=2, fontsize=8); fig.savefig(f'{RESULTS}/fig1_validation_awgn.png', dpi=300, bbox_inches='tight')
    print('PASS  uncoded AWGN BER matches theory (BPSK/QPSK within 15 %, QAM within the approximation)')

    # 3. Uncoded BPSK Rayleigh vs theory
    snrs = np.arange(0, 21, 4); sim = []; th = []
    for s in snrs:
        g = 10 ** (s / 10); t = 0.5 * (1 - np.sqrt(g / (1 + g)))
        v = uncoded_ber('BPSK', s, 'rayleigh', nb, rng)
        assert abs(v / t - 1) < 0.25, f'Rayleigh mismatch at {s} dB: {v} vs {t}'
        sim.append(v); th.append(t)
    fig, ax = plt.subplots(figsize=(7, 5)); ax.semilogy(snrs, th, '-', label='theory'); ax.semilogy(snrs, sim, 'o', label='simulation')
    ax.set(xlabel='Es/N0 = Eb/N0 (dB)', ylabel='BER', title='Uncoded BPSK over Rayleigh fading'); ax.grid(True, which='both'); ax.legend()
    fig.savefig(f'{RESULTS}/fig2_validation_rayleigh.png', dpi=300, bbox_inches='tight')
    print('PASS  uncoded BPSK Rayleigh BER matches theory')

    # 4. Coding blocks
    for r in ('1/2', '2/3', '3/4'):
        c = ConvCode(r); u = rng.integers(0, 2, (8, 324), dtype=np.uint8)
        assert np.array_equal(c.decode(20 * (1 - 2 * c.encode(u).astype(float)))[0], u)
    print('PASS  Viterbi decodes noiseless codewords at rates 1/2, 2/3, 3/4')
    for r in ('1/2', '2/3', '3/4', '5/6'):
        c = LDPCCode(r); u = rng.integers(0, 2, (8, c.k), dtype=np.uint8); x = c.encode(u)
        assert not ((c.H @ x.T) % 2).any(), 'H*c != 0'
        l = 8 * (1 - 2 * x.astype(float)); l[:, 10:13] *= -1
        assert np.array_equal(c.decode(l)[0], u), f'LDPC {r} failed to correct 3 flipped bits'
    print('PASS  LDPC codewords satisfy H*c=0 and 3 flipped bits are corrected (rates 1/2..5/6)')

    # 5. Coding gain at equal Eb/N0 (BPSK uncoded vs coded)
    fr = 100 if a.quick else 600; ebs = np.arange(0, 8, 1.0); curves = {}
    curves['Uncoded BPSK'] = [max(uncoded_ber('BPSK', e, 'awgn', 400000, rng), 1e-7) for e in ebs]
    for name, mod, cd, rate in (('Conv 1/2 + BPSK', 'BPSK', 'Conv', '1/2'), ('LDPC 1/2 + BPSK', 'BPSK', 'LDPC', '1/2')):
        code = get_code(cd, rate); v = []
        for e in ebs:
            es = e + 10 * np.log10(code.rate)                       # Es/N0 = Eb/N0 * R  (BPSK: 1 bit/symbol)
            er, _, _ = run_link(mod, code, np.full(fr, es), 'awgn', rng); v.append(max(er.sum() / (fr * code.k), 1e-7))
        curves[name] = v
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, v in curves.items(): ax.semilogy(ebs, v, 'o-', label=n)
    ax.set(xlabel='Eb/N0 (dB)', ylabel='BER', ylim=(1e-6, 1), title='Coding gain at equal Eb/N0'); ax.grid(True, which='both'); ax.legend()
    fig.savefig(f'{RESULTS}/fig3_coding_gain.png', dpi=300, bbox_inches='tight')
    assert curves['Conv 1/2 + BPSK'][5] < 0.1 * curves['Uncoded BPSK'][5], 'no coding gain (Conv)'
    assert curves['LDPC 1/2 + BPSK'][5] < 0.1 * curves['Uncoded BPSK'][5], 'no coding gain (LDPC)'
    print('PASS  Conv and LDPC show clear coding gain over uncoded BPSK')
    print('\nALL VALIDATION CHECKS PASSED. Figures: fig1, fig2, fig3 in results/')


if __name__ == '__main__':
    main()
