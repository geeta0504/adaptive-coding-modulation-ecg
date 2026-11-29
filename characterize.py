"""BER/FER vs Es/N0 for every mode (AWGN and Rayleigh). Results are cached in results/characterization.csv."""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from config import SEED, RESULTS, FER_TARGET
from modes import MODES, COLORS, STYLES, mode_code, frame_info, run_mode

BATCH = 25


def simulate(quick):
    rng = np.random.default_rng(SEED + 1); rows = []
    max_frames, max_err, step = (400, 20, 2) if quick else (3000, 100, 1)
    jobs = [(ch, m) for ch in ('awgn', 'rayleigh') for m in MODES]
    for ch, m in tqdm(jobs, desc='characterising modes'):
        k, n_sym, _ = frame_info(m['id']); zero_run = 0
        for snr in range(0, 31, step):
            if zero_run >= 2:       # no errors for two points in a row -> assume zero errors at higher SNR
                rows.append(dict(channel=ch, mode=m['id'], snr_db=snr, frames=0, ber=0., fer=0., iters=0., dec_s=0.)); continue
            fe = be = fr = 0; it = dt = 0.0
            while fr < max_frames and fe < max_err:
                b = min(BATCH, max_frames - fr)
                e, iters, t = run_mode(m['id'], np.full(b, snr), ch, rng)
                fe += int((e > 0).sum()); be += int(e.sum()); fr += b; it += iters.sum(); dt += t
            zero_run = zero_run + 1 if fe == 0 else 0
            rows.append(dict(channel=ch, mode=m['id'], snr_db=snr, frames=fr, ber=be / (fr * k), fer=fe / fr, iters=it / fr, dec_s=dt / fr))
    df = pd.DataFrame(rows)
    df['code'] = df['mode'].map({m['id']: m['code'] for m in MODES})
    df['efficiency'] = df['mode'].map({m['id']: frame_info(m['id'])[0] / frame_info(m['id'])[1] for m in MODES})  # actual info bits / symbol
    df['throughput'] = df['efficiency'] * (1 - df['fer'])
    return df


def thresholds(df, target, quick_frames=None):
    """Lowest Es/N0 with FER <= target, counted only if enough frames were simulated to resolve it."""
    need = int(np.ceil(3 / target)); out = {}
    for (ch, m), g in df.groupby(['channel', 'mode']):
        ok = g[(g.fer <= target) & ((g.frames >= need) | (g.frames == 0))]
        out[(ch, m)] = float(ok.snr_db.min()) if len(ok) else np.nan
    return out


def make_plots(df, th2, th3):
    for ch in ('awgn', 'rayleigh'):
        for metric, lab in (('ber', 'BER'), ('fer', 'FER')):
            fig, ax = plt.subplots(figsize=(8, 5.5))
            for m in MODES:
                g = df[(df.channel == ch) & (df['mode'] == m['id']) & (df.frames > 0)]
                ax.semilogy(g.snr_db, np.maximum(g[metric], 1e-5), color=COLORS[m['modulation']], ls=STYLES[m['code']], marker='.',
                            label=f"{m['id']}: {m['modulation']} {m['code']} {m['rate']}")
            if metric == 'fer': ax.axhline(FER_TARGET, color='k', lw=.8, ls=':')
            ax.set(xlabel='Es/N0 (dB)', ylabel=lab, ylim=(1e-5, 1.2), title=f'{lab} vs Es/N0 per AMC mode ({ch.upper()}); solid=LDPC, dashed=Conv')
            ax.grid(True, which='both', alpha=.4); ax.legend(fontsize=7, ncol=2); fig.savefig(f'{RESULTS}/fig_{ch}_{metric}.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    # efficiency vs threshold vs Shannon
    awg = df[df.channel == 'awgn']; eff = {m['id']: frame_info(m['id'])[0] / frame_info(m['id'])[1] for m in MODES}
    fig, ax = plt.subplots(figsize=(8, 5.5)); s = np.linspace(-2, 32, 200)
    ax.plot(s, np.log2(1 + 10 ** (s / 10)), 'k--', label='Shannon capacity log2(1+SNR)')
    gaps = []
    for m in MODES:
        t = th2[('awgn', m['id'])]
        if np.isfinite(t):
            ax.scatter(t, eff[m['id']], color=COLORS[m['modulation']], marker='o' if m['code'] == 'LDPC' else 's', zorder=3)
            ax.annotate(str(m['id']), (t, eff[m['id']]), xytext=(4, -10), textcoords='offset points', fontsize=8)
            gaps.append(dict(mode=m['id'], efficiency=round(eff[m['id']], 3), threshold_db=t, shannon_snr_db=round(10 * np.log10(2 ** eff[m['id']] - 1), 2),
                             gap_db=round(t - 10 * np.log10(2 ** eff[m['id']] - 1), 2)))
    ax.set(xlabel='Es/N0 needed for FER <= 1e-2 (dB)', ylabel='Spectral efficiency (info bits/symbol)', title='Each mode operates a few dB from Shannon capacity (AWGN)')
    ax.grid(alpha=.4); ax.legend(); fig.savefig(f'{RESULTS}/fig_efficiency_vs_shannon.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    gd = pd.DataFrame(gaps); gd.to_csv(f'{RESULTS}/shannon_gap.csv', index=False)
    print('\nGap to Shannon limit at FER 1e-2 (AWGN):\n', gd.to_string(index=False))
    # throughput vs SNR + adaptive envelope
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for m in MODES:
        g = awg[awg['mode'] == m['id']]; ax.plot(g.snr_db, g.throughput, color=COLORS[m['modulation']], ls=STYLES[m['code']], lw=1, alpha=.7)
    env = awg.groupby('snr_db').throughput.max(); ax.plot(env.index, env.values, 'r-', lw=2.5, label='Adaptive envelope (best mode per SNR)')
    ax.plot(s, np.log2(1 + 10 ** (s / 10)), 'k--', label='Shannon capacity'); ax.set_xlim(0, 30)
    ax.set(xlabel='Es/N0 (dB)', ylabel='Throughput = efficiency x (1-FER) (bits/symbol)', title='Adaptive envelope tracks capacity; fixed modes (thin lines) do not')
    ax.grid(alpha=.4); ax.legend(); fig.savefig(f'{RESULTS}/fig_throughput_vs_snr.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    # decoder complexity
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for m in MODES:
        if m['code'] == 'LDPC':
            g = awg[(awg['mode'] == m['id']) & (awg.frames > 0)]; axs[0].plot(g.snr_db, g.iters, color=COLORS[m['modulation']], label=f"{m['id']}: {m['modulation']} {m['rate']}")
    axs[0].set(xlabel='Es/N0 (dB)', ylabel='Average BP iterations', title='LDPC iterations fall as SNR rises'); axs[0].grid(alpha=.4); axs[0].legend(fontsize=7)
    ok = awg[awg.frames > 0]; t = ok.groupby('code').dec_s.mean() * 1000
    axs[1].bar(t.index, t.values, color=['tab:gray', 'tab:purple']); axs[1].set(ylabel='Decode time (ms/frame, batched Python)', title='Measured decoder time (relative only)'); axs[1].grid(axis='y', alpha=.4)
    fig.tight_layout(); fig.savefig(f'{RESULTS}/fig_decoder_complexity.png', dpi=300, bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); ap.add_argument('--force', action='store_true'); a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True); cache = f'{RESULTS}/characterization.csv'
    if os.path.exists(cache) and not a.force:
        print('Using cached', cache, '(use --force to rerun)'); df = pd.read_csv(cache)
    else:
        df = simulate(a.quick); df.to_csv(cache, index=False)
    th2, th3, th1 = thresholds(df, 1e-2), thresholds(df, 1e-3), thresholds(df, 1e-1)
    tab = pd.DataFrame([dict(channel=ch, mode=m, fer_1e2_db=th2[(ch, m)], fer_1e3_db=th3[(ch, m)], fer_1e1_db=th1[(ch, m)]) for (ch, m) in th2])
    tab.insert(2, 'description', tab['mode'].map({m['id']: f"{m['modulation']} {m['code']} {m['rate']}" for m in MODES}))
    tab.to_csv(f'{RESULTS}/threshold_table.csv', index=False)
    print('\nThreshold table (min Es/N0 in dB):\n', tab.to_string(index=False))
    make_plots(df, th2, th3)
    print('\nCharacterization done.')


if __name__ == '__main__':
    main()
