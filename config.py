"""Shared settings."""
SEED = 2026          # global random seed
N_INFO = 324         # info bits per frame for convolutional modes
LDPC_N = 648         # LDPC codeword length
FER_TARGET = 1e-2    # reliability target
MARGIN_DB = 1.5      # safety margin of the threshold controller
HYST_DB = 0.75       # extra margin before switching UP
FEEDBACK_DELAY = 2   # frames of feedback delay
EST_STD_DB = 1.0     # SNR-estimation error (std, dB)
MEAN_SNR_DB = 15.0   # mean SNR of the patient-monitoring traces
RESULTS = "results"
