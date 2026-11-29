"""Channel codes, all vectorised over a batch of frames.
 ConvCode : K=7 (171,133) octal, rate 1/2 + puncturing to 2/3, 3/4, soft Viterbi.
 LDPCCode : N=648, systematic H=[A|B], own sum-product (tanh rule) decoder.
Interface: encode(bits (B,k)) -> (B,n);  decode(llr (B,n)) -> (bits (B,k), iterations (B,)).
LLR convention: positive LLR -> bit 0."""
import numpy as np
from scipy import sparse

G = (0o171, 0o133)
_PAR = np.array([bin(x).count('1') & 1 for x in range(128)], dtype=np.uint8)
_PUNCT = {'1/2': [1, 1], '2/3': [1, 1, 1, 0], '3/4': [1, 1, 1, 0, 0, 1]}


class ConvCode:
    def __init__(self, rate='1/2', k=324):
        self.rate_str, self.k = rate, k
        self.T = k + 6                                         # info + 6 tail bits
        self.mask = np.resize(_PUNCT[rate], 2 * self.T).astype(bool)
        self.n = int(self.mask.sum())
        self.rate = k / self.n
        # trellis tables: for next-state ns the two predecessors and their output bits
        ns = np.arange(64)
        self.prev = np.stack([ns >> 1, (ns >> 1) | 32], 1)      # (64,2)
        reg = (self.prev << 1) | (ns & 1)[:, None]               # 7-bit register
        self.out = np.stack([_PAR[reg & G[0]], _PAR[reg & G[1]]], -1).astype(float)  # (64,2,2)
        self.ops = 128 * self.T                                   # add-compare-select ops / frame

    def encode(self, bits):
        b = np.asarray(bits, dtype=np.uint8)
        b = np.concatenate([b, np.zeros((b.shape[0], 6), np.uint8)], 1)
        outs = []
        for g in G:
            o = np.zeros_like(b)
            for i in range(7):
                if (g >> i) & 1:
                    o[:, i:] ^= b[:, :self.T - i]
            outs.append(o)
        mother = np.stack(outs, -1).reshape(b.shape[0], -1)     # c0 c1 c0 c1 ...
        return mother[:, self.mask]

    def decode(self, llr):
        llr = np.asarray(llr, float)
        B = llr.shape[0]
        full = np.zeros((B, 2 * self.T))
        full[:, self.mask] = llr                                  # punctured bits -> LLR 0
        pm = np.full((B, 64), 1e9); pm[:, 0] = 0
        dec = np.empty((self.T, B, 64), bool)
        for t in range(self.T):
            cost = self.out[..., 0] * full[:, 2 * t, None, None] + self.out[..., 1] * full[:, 2 * t + 1, None, None]
            cand = pm[:, self.prev] + cost                        # (B,64,2)
            x = cand[:, :, 1] < cand[:, :, 0]
            dec[t] = x
            pm = np.where(x, cand[:, :, 1], cand[:, :, 0])
            pm -= pm.min(1, keepdims=True)
        s = np.zeros(B, int); bits = np.zeros((B, self.T), np.uint8); ar = np.arange(B)
        for t in range(self.T - 1, -1, -1):                       # trellis ends in state 0
            bits[:, t] = s & 1
            s = self.prev[s, dec[t, ar, s].astype(int)]
        return bits[:, :self.k], np.zeros(B)


class LDPCCode:
    def __init__(self, rate='3/4', n=648, seed=2026, max_iter=30):
        r = eval(rate)
        self.rate_str, self.n, self.max_iter = rate, n, max_iter
        self.k = int(round(n * r)); m = n - self.k; self.rate = self.k / n
        rng = np.random.default_rng(seed + int(r * 100))
        A = np.zeros((m, self.k), np.uint8)                      # every info bit in exactly 3 checks
        for c in range(self.k):
            A[rng.choice(m, 3, replace=False), c] = 1
        B = np.eye(m, dtype=np.uint8); B[np.arange(1, m), np.arange(m - 1)] = 1   # dual diagonal
        self.A = A
        self.H = np.concatenate([A, B], 1)
        self.Hs = sparse.csr_matrix(self.H.astype(np.int32))
        chk, var = np.nonzero(self.H)                             # edge list
        self.E = len(chk); self.var = var; self.m = m
        deg = np.bincount(chk, minlength=m); dmax = deg.max()
        pad = np.full((m, dmax), self.E, int)                     # padded edge ids per check
        pos = np.zeros(m, int)
        for e, c in enumerate(chk):
            pad[c, pos[c]] = e; pos[c] += 1
        self.pad, self.valid = pad, pad < self.E
        self.edge_ids = pad[self.valid]
        self.V = sparse.csr_matrix((np.ones(self.E), (np.arange(self.E), var)), shape=(self.E, n))

    def encode(self, bits):
        u = np.asarray(bits, dtype=np.uint8)
        s = (u.astype(np.int32) @ self.A.T.astype(np.int32)) % 2   # A u
        p = np.cumsum(s, 1) % 2                                     # solves B p = A u (mod 2)
        return np.concatenate([u, p.astype(np.uint8)], 1)

    def decode(self, llr):
        llr = np.clip(np.asarray(llr, float), -50, 50)
        Bn = llr.shape[0]
        Q = np.zeros((Bn, self.E + 1)); Q[:, :self.E] = llr[:, self.var]; Q[:, self.E] = 50
        hard = np.zeros((Bn, self.n), np.uint8); iters = np.full(Bn, self.max_iter); done = np.zeros(Bn, bool)
        for it in range(1, self.max_iter + 1):
            T = np.tanh(Q / 2)[:, self.pad]                          # (B,m,dmax); pad edge -> tanh(25)=1
            sg = np.where(T < 0, -1.0, 1.0)
            la = np.log(np.maximum(np.abs(T), 1e-30))
            ext = np.exp(la.sum(2, keepdims=True) - la) * sg.prod(2, keepdims=True) * sg
            Rp = 2 * np.arctanh(np.clip(ext, -0.999999, 0.999999))
            R = np.zeros((Bn, self.E + 1)); R[:, self.edge_ids] = Rp[:, self.valid]
            post = llr + np.asarray(self.V.T @ R[:, :self.E].T).T     # (B,n)
            h = (post < 0).astype(np.uint8)
            ok = ~((self.Hs @ h.T.astype(np.int32)) % 2).any(0)
            new = ok & ~done
            hard[~done] = h[~done]                                    # freeze frames once converged
            iters[new] = it; done |= ok
            if done.all():
                break
            Q[:, :self.E] = post[:, self.var] - R[:, :self.E]
        return hard[:, :self.k], iters
