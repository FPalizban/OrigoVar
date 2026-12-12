"""Label model: combines the labeling functions without any truth labels.

Data-programming generative model (Ratner et al., NeurIPS 2016) for labeling functions
that each vote for one target class or abstain. Given the true class y, functions fire
independently with
    P(fire_j | y = target_j) = a_j        (recall of function j)
    P(fire_j | y != target_j) = b_j       (false-firing rate)
and class prior pi. Parameters are fitted by EM on the votes alone, with the constraint
a_j >= b_j (a function fires more often on its own class than elsewhere; this rules out
label switching), and a variant can only receive a class that at least one function
voted for (a rarely labelled class cannot absorb unrelated variants). Abstentions are part of the likelihood (abstain_informative=True);
the alternative, a weighted vote ignoring abstentions, is available for sensitivity
analyses but cannot learn class priors for rarely labelled classes. The posterior P(y | votes) is the probabilistic weak label; the estimated precision
P(y = target_j | fire_j) is reported for every function.
"""
from __future__ import annotations

import numpy as np


class LabelModel:
    def __init__(self, n_classes, n_iter=300, tol=1e-7, seed=0, abstain_informative=True):
        self.k, self.n_iter, self.tol, self.seed = n_classes, n_iter, tol, seed
        self.abstain_informative = abstain_informative

    def _targets(self, V):
        t = []
        for j in range(V.shape[1]):
            v = V[:, j]
            u = np.unique(v[v >= 0])
            t.append(int(u[0]) if len(u) else -1)
            if len(u) > 1:
                raise ValueError(f"labeling function {j} votes for several classes; split it")
        return np.array(t)

    def _loglik(self, F):
        n = F.shape[0]
        L = np.tile(np.log(self.prior), (n, 1))
        for j, c in enumerate(self.target):
            if c < 0:
                continue
            f = F[:, j]
            pa = np.where(np.arange(self.k) == c, self.a[j], self.b[j])          # P(fire | y) for every class
            L += f[:, None] * np.log(pa)[None, :]
            if self.abstain_informative:
                L += (1 - f)[:, None] * np.log(1 - pa)[None, :]
        # support constraint: a variant can only take a class that at least one function voted for
        support = np.zeros((n, self.k), bool)
        for j, c in enumerate(self.target):
            if c >= 0:
                support[:, c] |= F[:, j] > 0
        none = ~support.any(1)
        support[none] = True
        return np.where(support, L, -1e9)

    def fit(self, V):
        V = np.asarray(V, dtype=np.int64)
        self.target = self._targets(V)
        F = (V >= 0).astype(float)
        n, m = V.shape
        k = self.k
        # initial posterior: soft majority vote (+ a small uniform floor)
        Q = np.full((n, k), 0.05)
        for j, c in enumerate(self.target):
            if c >= 0:
                Q[:, c] += F[:, j]
        Q /= Q.sum(1, keepdims=True)
        prev = -np.inf
        eps = 1e-4
        for it in range(self.n_iter):
            self.prior = np.clip(Q.mean(0), 1e-6, None); self.prior /= self.prior.sum()
            self.a, self.b = np.zeros(m), np.zeros(m)
            for j, c in enumerate(self.target):
                if c < 0:
                    continue
                q = Q[:, c]
                a = (q * F[:, j]).sum() / max(q.sum(), 1e-9)
                b = ((1 - q) * F[:, j]).sum() / max((1 - q).sum(), 1e-9)
                if a < b:                                  # identifiability constraint a_j >= b_j
                    a = b = (a * q.sum() + b * (1 - q).sum()) / n
                self.a[j], self.b[j] = np.clip(a, eps, 1 - eps), np.clip(b, eps, 1 - eps)
            L = self._loglik(F)
            mx = L.max(1, keepdims=True)
            ll = float((mx[:, 0] + np.log(np.exp(L - mx).sum(1))).sum())
            Q = np.exp(L - mx); Q /= Q.sum(1, keepdims=True)
            if abs(ll - prev) < self.tol * max(1.0, abs(ll)):
                break
            prev = ll
        self.n_iter_run, self.loglik = it + 1, ll
        self.lf_accuracy = []
        for j, c in enumerate(self.target):
            fired = F[:, j] > 0
            self.lf_accuracy.append(float(Q[fired, c].mean()) if (c >= 0 and fired.any()) else np.nan)
        return self

    def predict_proba(self, V):
        V = np.asarray(V, dtype=np.int64)
        F = (V >= 0).astype(float)
        L = self._loglik(F)
        L -= L.max(1, keepdims=True)
        P = np.exp(L); P /= P.sum(1, keepdims=True)
        P[F.sum(1) == 0] = np.nan                           # no vote at all -> unlabelled
        return P

    def to_dict(self):
        return {"k": self.k, "abstain_informative": self.abstain_informative,
                "prior": self.prior.tolist(), "a": self.a.tolist(), "b": self.b.tolist(),
                "target": self.target.tolist(), "lf_accuracy": self.lf_accuracy, "n_iter": self.n_iter_run,
                "loglik": self.loglik}

    @classmethod
    def from_dict(cls, d):
        lm = cls(d["k"], abstain_informative=d.get("abstain_informative", True))
        lm.prior, lm.a, lm.b = np.array(d["prior"]), np.array(d["a"]), np.array(d["b"])
        lm.target, lm.lf_accuracy = np.array(d["target"]), d["lf_accuracy"]
        return lm
