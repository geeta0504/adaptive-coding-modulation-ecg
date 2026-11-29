"""AMC controllers: threshold-based (derived from simulation), report look-up table, fixed modes, oracle, RL table."""
import numpy as np
from modes import MODES

EFF = {m['id']: m['efficiency'] for m in MODES}


def load_thresholds(table, channel, column):
    """dict mode -> threshold SNR (dB); modes that never reach the target get +inf (never selected)."""
    t = table[table.channel == channel]
    return {int(r['mode']): (float(r[column]) if np.isfinite(r[column]) else np.inf) for _, r in t.iterrows()}


def threshold_policy(est, current, thr, margin, hyst):
    """Highest-efficiency mode with threshold + margin <= estimated SNR (ties: lower threshold).
    Switch down immediately; switch up only if est exceeds threshold + margin + hyst."""
    ok = [i for i in thr if thr[i] + margin <= est]
    if not ok:
        return 1                                           # most robust mode
    best = max(ok, key=lambda i: (EFF[i], -thr[i]))
    if current is not None and EFF[best] > EFF[current] and est < thr[best] + margin + hyst:
        return current                                     # hysteresis: stay
    return best


def report_table(est):
    """SNR-to-MCS table from the project report (Table 1)."""
    return 1 if est < 3 else 2 if est < 8 else 3 if est < 14 else 6 if est <= 20 else 10


def select(policy, est, current, thr, margin, hyst, rl_table=None):
    if policy == 'sim_threshold': return threshold_policy(est, current, thr, margin, hyst)
    if policy == 'oracle':        return threshold_policy(est, None, thr, 0.0, 0.0)
    if policy == 'report_table':  return report_table(est)
    if policy == 'fixed_robust':  return 1       # BPSK  Conv 1/2
    if policy == 'fixed_mid':     return 6       # 16QAM LDPC 3/4
    if policy == 'fixed_high':    return 10      # 64QAM LDPC 5/6
    if policy == 'rl':            return int(rl_table[int(np.clip(round(est), 0, len(rl_table) - 1))])
    raise ValueError(policy)
