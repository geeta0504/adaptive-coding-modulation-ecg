"""Tabular Q-learning AMC agent.
State  = estimated SNR bin (1 dB, 0..30).   Action = mode index (1..10).
Reward = mode efficiency if the frame succeeds, -PENALTY if it fails (PENALTY = 2 x max efficiency).
The chosen mode does not change the next channel state, so the discount is 0 (a contextual bandit,
the simplest form of Q-learning). Training samples success ~ Bernoulli(1-FER) from the saved AWGN FER table;
the learned policy is then tested with the REAL link on traces that were never used in training."""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import *
from modes import MODES
from channel import snr_trace
from controller import load_thresholds
from simulate_amc import run_policy, LABELS

PENALTY = 2 * max(m['efficiency'] for m in MODES)
NB = 31


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); a = ap.parse_args()
    path = f'{RESULTS}/characterization.csv'
    if not os.path.exists(path): raise SystemExit('Run characterize.py first.')
    df = pd.read_csv(path); df = df[df.channel == 'awgn']
    grid = np.arange(31); fer_tab = np.array([np.interp(grid, g.snr_db, g.fer) for _, g in sorted(df.groupby('mode'))])   # (10,31)
    fer_at = lambda m, s: np.interp(s, grid, fer_tab[m])
    eff = np.array([m['efficiency'] for m in MODES]); rng = np.random.default_rng(SEED + 3)
    Q = np.zeros((NB, 10)); N = np.zeros((NB, 10)); episodes = 300 if a.quick else 1500; L = 200; curve = []
    for ep in range(episodes):
        eps = max(0.05, 1 - ep / (0.6 * episodes))
        snrs = snr_trace('shadowing', L, rng.uniform(3, 27), rng); tot = 0
        for i in range(L):
            est = snrs[max(i - FEEDBACK_DELAY, 0)] + rng.normal(0, EST_STD_DB); s = int(np.clip(round(est), 0, NB - 1))
            act = int(rng.integers(10)) if rng.random() < eps else int(np.argmax(Q[s]))
            r = eff[act] if rng.random() > fer_at(act, np.clip(snrs[i], 0, 30)) else -PENALTY
            N[s, act] += 1; Q[s, act] += max(1 / N[s, act] ** 0.6, 0.02) * (r - Q[s, act]); tot += r
        curve.append(tot / L)
    policy = np.where(N.sum(1) > 0, np.argmax(Q, 1) + 1, 1)
    pd.DataFrame({'snr_bin_db': range(NB), 'mode': policy}).to_csv(f'{RESULTS}/rl_policy.csv', index=False)

    c = np.convolve(curve, np.ones(20) / 20, 'valid'); fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve, alpha=.3, label='episode'); ax.plot(np.arange(19, episodes), c, label='20-episode average')
    ax.set(xlabel='Training episode', ylabel='Mean reward per frame', title='Q-learning reward rises during training'); ax.grid(alpha=.4); ax.legend()
    fig.savefig(f'{RESULTS}/fig_rl_learning.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5)); im = ax.imshow(Q.T, aspect='auto', origin='lower', extent=[-.5, NB - .5, .5, 10.5], cmap='viridis')
    ax.step(np.arange(NB), policy, where='mid', color='r', lw=2, label='greedy policy'); fig.colorbar(im, label='Q-value')
    ax.set(xlabel='Estimated Es/N0 (dB)', ylabel='Mode', yticks=range(1, 11), title='Learned AMC policy (red) over Q-values'); ax.legend(); fig.savefig(f'{RESULTS}/fig_rl_policy.png', dpi=300, bbox_inches='tight'); plt.close(fig)

    # held-out test with the real link (traces never seen in training)
    tab = pd.read_csv(f'{RESULTS}/threshold_table.csv'); thr = load_thresholds(tab, 'awgn', 'fer_1e2_db'); n = 600 if a.quick else 5000; rows = []
    for trace, seed in (('shadowing', SEED + 500), ('walk', SEED + 501)):
        snrs = snr_trace(trace, n, MEAN_SNR_DB, np.random.default_rng(seed))
        for p in ('rl', 'sim_threshold', 'report_table', 'fixed_robust', 'fixed_mid', 'oracle'):
            r, _ = run_policy(p, snrs, 'awgn', thr, rng, rl_table=policy); rows.append(dict(trace=trace, controller=p, **r))
    out = pd.DataFrame(rows); out.to_csv(f'{RESULTS}/rl_comparison.csv', index=False); print(out.round(4).to_string(index=False))
    sh = out[out.trace == 'shadowing'].set_index('controller'); rl, th = sh.loc['rl'], sh.loc['sim_threshold']
    verdict = 'RL gives higher throughput' if rl.throughput > th.throughput else 'RL does not beat the threshold controller on throughput'
    verdict += ' and ' + ('meets' if rl.fer <= FER_TARGET else 'misses') + f' the FER target (RL FER {rl.fer:.4f}, threshold FER {th.fer:.4f}).'
    print('\nHeld-out shadowing trace:', verdict); open(f'{RESULTS}/rl_conclusion.txt', 'w').write(verdict + '\n')


if __name__ == '__main__':
    main()
