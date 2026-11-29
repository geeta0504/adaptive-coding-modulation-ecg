# Adaptive Modulation and Coding (AMC) for Wireless Patient Monitoring
Information Theory and Coding mini-project. A transmitter picks one of 10 (modulation, code) modes per frame from a
delayed, noisy SNR estimate, to maximise throughput while keeping the frame error rate (FER) at or below 1e-2.

## How to run (VS Code, Windows)
```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python validate.py --quick     # check every block against theory FIRST
python run_all.py --quick      # about 2 minutes
python run_all.py --full       # full quality, longer (see below)
```
Every script also runs alone: `validate.py`, `characterize.py [--force]`, `simulate_amc.py`, `rl_agent.py`.
All outputs go to `results/`. Characterisation is cached in `results/characterization.csv`.
Everything is seeded (`SEED` in `config.py`), so the same command gives the same numbers.

## System
```
bits -> encoder (Conv / LDPC) -> Gray mapper -> AWGN or Rayleigh -> soft demapper (LLR) -> decoder -> frame OK?
  ^                                                  |
  |        delayed + noisy SNR estimate  <-----------+
  +---------------- AMC controller (picks the mode for the next frame)
```
**SNR definition.** Es/N0 in dB, unit average symbol energy, complex noise N0 = 10^(-Es/N0/10) (I and Q each N0/2).
Eb/N0 = Es/N0 - 10 log10(bits_per_symbol x code_rate).

**Modes** (efficiency = code rate x bits/symbol)

| ID | Modulation | Code | Rate | Efficiency |
|---:|---|---|---:|---:|
| 1 | BPSK | Conv | 1/2 | 0.5 |
| 2 | QPSK | Conv | 1/2 | 1.0 |
| 3 | QPSK | LDPC | 3/4 | 1.5 |
| 4 | 16QAM | Conv | 1/2 | 2.0 |
| 5 | 16QAM | LDPC | 1/2 | 2.0 |
| 6 | 16QAM | LDPC | 3/4 | 3.0 |
| 7 | 64QAM | Conv | 2/3 | 4.0 |
| 8 | 64QAM | LDPC | 2/3 | 4.0 |
| 9 | 64QAM | LDPC | 3/4 | 4.5 |
| 10 | 64QAM | LDPC | 5/6 | 5.0 |

## Implementation (all in plain NumPy, no hidden libraries)
* `modulation.py` Gray BPSK/QPSK/16-QAM/64-QAM, max-log LLR demapper (positive LLR = bit 0).
* `coding.py` Convolutional K=7 (171,133) octal, soft Viterbi, puncturing to 2/3 and 3/4, 6 tail bits.
  LDPC N=648, rates 1/2, 2/3, 3/4, 5/6, own **sum-product (tanh rule)** decoder, max 30 iterations, early stop at zero syndrome.
* `channel.py` AWGN, flat Rayleigh block fading (one gain per frame, receiver knows it), SNR traces
  (`shadowing` = AR(1) log-normal shadowing, std 4 dB; `walk` = sinusoid + random walk; `combined` = shadowing + Rayleigh).
* `controller.py` AMC threshold controller, report look-up table (Table 1 of the project report), fixed modes, oracle.
* `modes.py` mode table and the batched link simulation. `validate.py`, `characterize.py`, `simulate_amc.py`, `rl_agent.py`.

## Controllers
* **AMC threshold**: highest-efficiency mode whose simulated threshold (min Es/N0 for FER <= 1e-2) + 1.5 dB margin <= estimated SNR.
  Hysteresis: switch up only if the estimate exceeds the next threshold by an extra 0.75 dB; switch down immediately.
* **Report table**: the fixed SNR-to-MCS table from the project report.
* **Fixed**: BPSK-Conv1/2, 16QAM-LDPC3/4, 64QAM-LDPC5/6. **Oracle**: perfect SNR, no delay, no margin.
* **Q-learning**: state = estimated SNR bin, action = mode; trained on sampled FERs, tested with the real link on unseen traces.

Estimator: true SNR + Gaussian error (std 1 dB), feedback delay 2 frames.

## Results (`results/`)
`fig1..3` validation (uncoded BER vs theory, Rayleigh, coding gain) | `fig_awgn_ber/fer`, `fig_rayleigh_ber/fer` |
`threshold_table.csv` (FER 1e-2, 1e-3, and 1e-1 for Rayleigh) | `fig_efficiency_vs_shannon.png`, `shannon_gap.csv` |
`fig_throughput_vs_snr.png` | `fig_decoder_complexity.png` | `fig_timeseries.png` | `fig_controller_comparison.png`,
`controller_comparison.csv` | `fig_sweeps.png` (estimation error, margin, delay), `fig_margin_tradeoff.png` |
`report_table_check.csv` | `fig_rl_learning.png`, `fig_rl_policy.png`, `rl_comparison.csv` | **`key_conclusions.txt`** (five numeric conclusions of the run).

## Information-theory discussion
Shannon's channel coding theorem says reliable communication is possible at any rate below capacity C = log2(1+SNR) (AWGN),
but it needs long codes. Our modes use 648-bit blocks and a 1e-2 FER target, so each needs several dB more than capacity
(`shannon_gap.csv`). Short blocks, suboptimal decoding and the finite mode set all contribute to this gap. AMC switches among modes,
so its throughput follows the upper envelope of the individual mode curves, which tracks the capacity curve far better than any one fixed mode
(`fig_throughput_vs_snr.png`). The price is the estimation error, feedback delay and margin that the sweeps quantify.

## Assumptions and limitations (state these in the report)
* Throughput = delivered info bits / channel symbols used. A frame with any bit error is discarded (delivers 0 bits).
  Nominal efficiency ignores the 6 Conv tail bits; the actual efficiency (e.g. 0.491 instead of 0.5) is used in all measurements.
* The LDPC code is a simple random sparse code (every info bit in 3 checks, dual-diagonal parity), **not** a standards (802.11n/5G) code,
  so it is weaker than a designed code. At equal rate the K=7 convolutional code is as good or better at this short length.
  `pyldpc`/`commpy` are not needed.
* Flat fading only, one Rayleigh gain per frame, perfect receiver CSI, no retransmission or diversity. Without these, Rayleigh cannot reach
  FER 1e-2 below 30 dB for high-rate modes, so the `combined` trace uses 1e-1 thresholds from the Rayleigh table.
* Feedback is a delayed noisy SNR sample, with no overhead.
* Energy model (relative units): transmit energy = number of symbols (P_tx x T_symbol = 1); decoder energy = 0.001 per elementary operation
  (Viterbi: 128 x trellis steps; LDPC: 2 x edges x measured iterations). Energy per delivered bit = total energy / delivered info bits. Not a hardware estimate.
* The Q-learning discount is 0 because the chosen mode does not influence the next channel state (contextual bandit).
* Thresholds come from finite Monte-Carlo runs; `--quick` uses 2 dB steps and few frames and is only for a demo.
* Fixed 16QAM-LDPC3/4 can show a higher raw throughput than AMC on some traces, but only by violating the FER target.
