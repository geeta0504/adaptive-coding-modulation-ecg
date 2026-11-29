"""Compare AMC controllers on time-varying channel traces (real link simulation, batched)."""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import *
from modes import MODES, mode_code, frame_info, run_mode
from channel import snr_trace
from controller import load_thresholds, select

POLICIES = ['sim_threshold', 'report_table', 'fixed_robust', 'fixed_mid', 'fixed_high', 'oracle']
LABELS = {'sim_threshold': 'AMC threshold', 'report_table': 'Report table', 'fixed_robust': 'Fixed BPSK-Conv1/2',
          'fixed_mid': 'Fixed 16QAM-LDPC3/4', 'fixed_high': 'Fixed 64QAM-LDPC5/6', 'oracle': 'Oracle', 'rl': 'Q-learning'}
E_OP = 1e-3     # energy of one decoder operation, in units of "energy of one transmitted symbol"
TRACES = {'shadowing': 'awgn', 'walk': 'awgn', 'combined': 'rayleigh'}    # trace -> link channel


def run_policy(policy, snrs, channel, thr, rng, est_std=EST_STD_DB, delay=FEEDBACK_DELAY, margin=MARGIN_DB, hyst=HYST_DB, rl_table=None):
    """Controller picks a mode per frame from a delayed, noisy SNR estimate; frames are then simulated
    through the real link (grouped by mode and run in batches)."""
    n = len(snrs); idx = np.arange(n)
    est = snrs[np.maximum(idx - delay, 0)] + rng.normal(0, est_std, n)
    if policy == 'oracle': est = snrs
    modes = np.empty(n, int); cur = None
    for i in range(n):
        cur = select(policy, est[i], cur, thr, margin, hyst, rl_table); modes[i] = cur
    fail = np.zeros(n, bool); berr = np.zeros(n); iters = np.zeros(n)
    for m in np.unique(modes):
        where = np.flatnonzero(modes == m)
        for c in range(0, len(where), 200):
            w = where[c:c + 200]; e, it, _ = run_mode(int(m), snrs[w], channel, rng)
            fail[w] = e > 0; berr[w] = e; iters[w] = it
    k = np.array([frame_info(m)[0] for m in modes]); sym = np.array([frame_info(m)[1] for m in modes])
    ops = np.array([frame_info(m)[2] for m in modes], float)
    ops = np.where([MODES[m - 1]['code'] == 'LDPC' for m in modes], ops * iters, ops)       # LDPC: ops x measured iterations
    delivered = np.where(fail, 0, k)                          # a failed frame delivers nothing
    energy = (sym + E_OP * ops).sum()                         # P_tx*T_frame (= symbols) + decoder energy
    res = dict(throughput=delivered.sum() / sym.sum(), fer=fail.mean(), ber=berr.sum() / k.sum(),
               switch_rate=np.mean(modes[1:] != modes[:-1]), mean_mode=modes.mean(),
               energy_per_bit=energy / max(delivered.sum(), 1))
    return res, dict(est=est, modes=modes, fail=fail, delivered=delivered, sym=sym)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); ap.add_argument('--frames', type=int); a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True); n = a.frames or (800 if a.quick else 5000)
    tab = pd.read_csv(f'{RESULTS}/threshold_table.csv')
    thr_awgn = load_thresholds(tab, 'awgn', 'fer_1e2_db'); thr_ray = load_thresholds(tab, 'rayleigh', 'fer_1e1_db')
    rng = np.random.default_rng(SEED + 2); rows = []; keep = {}
    for trace, ch in TRACES.items():
        snrs = snr_trace(trace, n, MEAN_SNR_DB, np.random.default_rng(SEED + 10 + len(trace)))
        thr = thr_awgn if ch == 'awgn' else thr_ray
        for p in POLICIES:
            r, d = run_policy(p, snrs, ch, thr, rng); rows.append(dict(trace=trace, controller=p, **r))
            if trace == 'shadowing' and p == 'sim_threshold': keep = dict(snrs=snrs, **d)
    df = pd.DataFrame(rows); df.to_csv(f'{RESULTS}/controller_comparison.csv', index=False)
    print(df.round(4).to_string(index=False))

    # bar charts
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for j, (trace, g) in enumerate(df.groupby('trace', sort=False)):
        lab = [LABELS[c] for c in g.controller]
        axs[0, j].bar(lab, g.throughput, color=['tab:red' if c == 'sim_threshold' else 'tab:gray' for c in g.controller])
        axs[0, j].set(title=f'{trace} trace ({TRACES[trace].upper()})', ylabel='Throughput (info bits/symbol)')
        axs[1, j].bar(lab, g.fer, color=['tab:red' if c == 'sim_threshold' else 'tab:gray' for c in g.controller]); axs[1, j].set_yscale('log')
        axs[1, j].axhline(FER_TARGET, color='k', ls=':'); axs[1, j].set(ylabel='Frame error rate (log)')
        for ax in axs[:, j]: ax.tick_params(axis='x', rotation=40, labelsize=7); ax.grid(axis='y', alpha=.4)
    fig.suptitle('Controller comparison (dotted line = FER target 1e-2)'); fig.tight_layout(); fig.savefig(f'{RESULTS}/fig_controller_comparison.png', dpi=300); plt.close(fig)

    # time series
    s = slice(0, 300); x = np.arange(300)
    fig, axs = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    axs[0].plot(x, keep['snrs'][s], label='true SNR'); axs[0].plot(x, keep['est'][s], alpha=.7, label='delayed noisy estimate'); axs[0].set_ylabel('Es/N0 (dB)'); axs[0].legend()
    axs[1].step(x, keep['modes'][s], where='post'); axs[1].set(ylabel='Selected mode (1-10)', yticks=range(1, 11))
    axs[2].plot(x, keep['delivered'][s] / keep['sym'][s]); axs[2].set_ylabel('Delivered bits/symbol')
    axs[3].vlines(x[keep['fail'][s]], 0, 1, color='r'); axs[3].set(ylabel='Frame error', yticks=[], xlabel='Frame number')
    for ax in axs: ax.grid(alpha=.4)
    fig.suptitle('AMC threshold controller on the shadowing trace: mode follows the channel'); fig.tight_layout(); fig.savefig(f'{RESULTS}/fig_timeseries.png', dpi=300); plt.close(fig)

    # sweeps (threshold controller on the shadowing trace)
    base = snr_trace('shadowing', n, MEAN_SNR_DB, np.random.default_rng(SEED + 99)); sw = {}
    for name, vals, kw in (('estimation_error', [0, 1, 2, 3, 4], 'est_std'), ('margin', [0, 1, 2, 3, 4], 'margin'), ('feedback_delay', [0, 2, 4, 6, 8, 10], 'delay')):
        out = []
        for v in vals:
            r, _ = run_policy('sim_threshold', base, 'awgn', thr_awgn, rng, **{kw: v}); out.append(dict(value=v, throughput=r['throughput'], fer=r['fer']))
        sw[name] = pd.DataFrame(out); sw[name].to_csv(f'{RESULTS}/sweep_{name}.csv', index=False)
    fig, axs = plt.subplots(2, 3, figsize=(14, 7)); xl = {'estimation_error': 'SNR-estimate error std (dB)', 'margin': 'Safety margin (dB)', 'feedback_delay': 'Feedback delay (frames)'}
    for j, (name, d) in enumerate(sw.items()):
        axs[0, j].plot(d.value, d.throughput, 'o-'); axs[0, j].set(xlabel=xl[name], ylabel='Throughput (bits/symbol)')
        axs[1, j].semilogy(d.value, np.maximum(d.fer, 1e-4), 'o-', color='tab:red'); axs[1, j].axhline(FER_TARGET, color='k', ls=':'); axs[1, j].set(xlabel=xl[name], ylabel='FER')
        for ax in axs[:, j]: ax.grid(alpha=.4)
    fig.suptitle('Sensitivity of the AMC threshold controller (dotted = FER target)'); fig.tight_layout(); fig.savefig(f'{RESULTS}/fig_sweeps.png', dpi=300); plt.close(fig)
    m = sw['margin']; fig, ax = plt.subplots(figsize=(6, 4.5)); ax.plot(m.fer, m.throughput, 'o-')
    for _, r in m.iterrows(): ax.annotate(f"{r.value:.0f} dB", (r.fer, r.throughput), xytext=(4, 4), textcoords='offset points')
    ax.set(xlabel='FER', ylabel='Throughput (bits/symbol)', title='Margin trades throughput for reliability'); ax.grid(alpha=.4); fig.savefig(f'{RESULTS}/fig_margin_tradeoff.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # report-table check: bottom edge of each range vs measured threshold of its mode
    ranges = [(1, 0, '<3'), (2, 3, '3-8'), (3, 8, '8-14'), (6, 14, '14-20'), (10, 20, '>20')]; rt = []
    for mode, lo, name in ranges:
        t = thr_awgn.get(mode, np.inf); d = lo - t
        rt.append(dict(range_db=name, mode=mode, mode_threshold_db=t, bottom_of_range_db=lo, headroom_db=d,
                       verdict='too aggressive (FER>1e-2 at range bottom)' if d < 0 else 'conservative' if d > 3 else 'about right'))
    rt = pd.DataFrame(rt); rt.to_csv(f'{RESULTS}/report_table_check.csv', index=False); print('\nReport table vs measured thresholds (AWGN):\n', rt.to_string(index=False))

    sh = df[df.trace == 'shadowing'].set_index('controller'); S, R, H, O, T = (sh.loc[c] for c in ('sim_threshold', 'fixed_robust', 'fixed_high', 'oracle', 'report_table'))
    lines = [f"Frames per controller per trace: {n}; mean SNR {MEAN_SNR_DB} dB, shadowing std 4 dB, delay {FEEDBACK_DELAY} frames, estimate error {EST_STD_DB} dB (shadowing trace).",
             f"1. AMC threshold controller: throughput {S.throughput:.3f} bits/symbol vs fixed BPSK-Conv {R.throughput:.3f} ({S.throughput / R.throughput:.1f}x higher).",
             f"2. Reliability: AMC FER {S.fer:.4f} vs fixed 64QAM-LDPC5/6 FER {H.fer:.4f} (target {FER_TARGET}).",
             f"3. Oracle (perfect SNR, no delay) throughput {O.throughput:.3f}; AMC reaches {100 * S.throughput / O.throughput:.0f}% of it (FER oracle {O.fer:.4f}).",
             f"4. Report look-up table: throughput {T.throughput:.3f}, FER {T.fer:.4f} (see report_table_check.csv for where it is too aggressive).",
             f"5. Switch rate {S.switch_rate:.3f}/frame, energy {S.energy_per_bit:.3f} (units of symbol energy) per delivered bit vs {R.energy_per_bit:.3f} for fixed BPSK-Conv."]
    open(f'{RESULTS}/key_conclusions.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n'); print('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
