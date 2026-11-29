"""AMC mode table and the batched link simulation."""
import time
import numpy as np
from coding import ConvCode, LDPCCode
from modulation import BPS, modulate, demap_llr
from channel import apply
from config import N_INFO

MODES = [
    {'id': 1,  'modulation': 'BPSK',  'code': 'Conv', 'rate': '1/2', 'efficiency': 0.5},
    {'id': 2,  'modulation': 'QPSK',  'code': 'Conv', 'rate': '1/2', 'efficiency': 1.0},
    {'id': 3,  'modulation': 'QPSK',  'code': 'LDPC', 'rate': '3/4', 'efficiency': 1.5},
    {'id': 4,  'modulation': '16QAM', 'code': 'Conv', 'rate': '1/2', 'efficiency': 2.0},
    {'id': 5,  'modulation': '16QAM', 'code': 'LDPC', 'rate': '1/2', 'efficiency': 2.0},
    {'id': 6,  'modulation': '16QAM', 'code': 'LDPC', 'rate': '3/4', 'efficiency': 3.0},
    {'id': 7,  'modulation': '64QAM', 'code': 'Conv', 'rate': '2/3', 'efficiency': 4.0},
    {'id': 8,  'modulation': '64QAM', 'code': 'LDPC', 'rate': '2/3', 'efficiency': 4.0},
    {'id': 9,  'modulation': '64QAM', 'code': 'LDPC', 'rate': '3/4', 'efficiency': 4.5},
    {'id': 10, 'modulation': '64QAM', 'code': 'LDPC', 'rate': '5/6', 'efficiency': 5.0},
]
COLORS = {'BPSK': 'tab:blue', 'QPSK': 'tab:green', '16QAM': 'tab:orange', '64QAM': 'tab:red'}
STYLES = {'Conv': '--', 'LDPC': '-'}
_CODES = {}


def get_code(code, rate):
    if (code, rate) not in _CODES:
        _CODES[(code, rate)] = ConvCode(rate, N_INFO) if code == 'Conv' else LDPCCode(rate)
    return _CODES[(code, rate)]


def mode_code(mode_id):
    m = MODES[mode_id - 1]
    return get_code(m['code'], m['rate'])


def frame_info(mode_id):
    """info bits, channel symbols and ops of the decoder for one frame of this mode."""
    m = MODES[mode_id - 1]; c = mode_code(mode_id); bps = BPS[m['modulation']]
    n_sym = -(-c.n // bps)
    ops = c.ops if m['code'] == 'Conv' else 2 * c.E          # ops per decoder iteration (LDPC)
    return c.k, n_sym, ops


def run_link(modulation, code, snr_db, channel, rng):
    """Simulate B frames (B = len(snr_db), each at its own Es/N0).
    Returns bit errors (B,), decoder iterations (B,), decode time (s) of the batch."""
    snr = np.atleast_1d(np.asarray(snr_db, float)); B = len(snr)
    bits = rng.integers(0, 2, (B, code.k), dtype=np.uint8)
    coded = code.encode(bits)
    pad = (-coded.shape[1]) % BPS[modulation]
    tx = modulate(np.pad(coded, ((0, 0), (0, pad))), modulation)
    rx, n0, h = apply(tx, snr, channel, rng)
    llr = demap_llr(rx, n0, modulation, h)[:, :coded.shape[1]]
    t0 = time.perf_counter()
    dec, iters = code.decode(llr)
    dt = time.perf_counter() - t0
    return (dec != bits).sum(1), iters, dt


def run_mode(mode_id, snr_db, channel, rng):
    m = MODES[mode_id - 1]
    return run_link(m['modulation'], mode_code(mode_id), snr_db, channel, rng)
