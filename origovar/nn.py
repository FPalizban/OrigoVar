"""Neural end model in plain NumPy (no deep-learning framework needed on the cluster).

Architecture (TabM-style parameter-efficient ensemble, Gorishniy et al., ICLR 2025):
k members share every weight matrix; each member has its own input/output scaling
vectors (BatchEnsemble adapters) and biases, so the k members disagree cheaply and the
averaged prediction is an ensemble.

    h1 = ReLU(((x * r1_i) W1) * s1_i + b1_i)       dropout
    h2 = ReLU(((h1 * r2_i) W2) * s2_i + b2_i)      dropout
    z_i = ((h2 * r3_i) W3) * s3_i + b3_i           class logits of member i
    x_hat = mean_i(h2) Wr + br                      reconstruction of masked inputs

Losses
  * generalized cross-entropy (Zhang & Sabuncu, NeurIPS 2018) on the label model's
    probabilistic labels: sum_c y_c (1 - p_c^q) / q  (robust to label noise);
  * masked-feature denoising: on a second pass, a random 25% of standardized inputs are
    set to 0 and reconstructed from the shared trunk (self-supervised; the "generative"
    component, switchable for ablation). The classifier itself only sees clean inputs.
Optimiser: AdamW with gradient clipping; early stopping on validation patients;
temperature scaling of the ensemble on validation patients.
"""
from __future__ import annotations

import pickle

import numpy as np
from scipy.optimize import minimize_scalar


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class EnsembleMLP:
    def __init__(self, d_in, n_classes, hidden=256, k=8, dropout=0.15, recon=True, recon_weight=0.5,
                 mask_rate=0.25, q=0.7, lr=1e-3, weight_decay=1e-4, seed=0):
        self.d, self.C, self.H, self.k = d_in, n_classes, hidden, k
        self.p, self.recon, self.wrec, self.mask_rate, self.q = dropout, recon, recon_weight, mask_rate, q
        self.lr, self.wd = lr, weight_decay
        self.rng = np.random.default_rng(seed)
        r = self.rng
        f32 = np.float32
        he = lambda a, b: (r.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(f32)
        sign = lambda a, b: np.where(r.random((a, b)) < 0.5, -1.0, 1.0).astype(f32)
        self.P = {
            "W1": he(d_in, hidden), "r1": sign(k, d_in), "s1": sign(k, hidden), "b1": np.zeros((k, hidden), f32),
            "W2": he(hidden, hidden), "r2": np.ones((k, hidden), f32), "s2": np.ones((k, hidden), f32),
            "b2": np.zeros((k, hidden), f32),
            "W3": (r.standard_normal((hidden, n_classes)) * np.sqrt(1.0 / hidden)).astype(f32),
            "r3": np.ones((k, hidden), f32), "s3": np.ones((k, n_classes), f32), "b3": np.zeros((k, n_classes), f32),
            "Wr": (r.standard_normal((hidden, d_in)) * np.sqrt(1.0 / hidden)).astype(f32), "br": np.zeros(d_in, f32),
        }
        self.m = {n: np.zeros_like(v) for n, v in self.P.items()}
        self.v = {n: np.zeros_like(v) for n, v in self.P.items()}
        self.t = 0
        self.T = 1.0

    # ------------------------------------------------------------------ core --
    def _forward(self, x, train):
        P, k = self.P, self.k
        c = {}
        xr = x[:, None, :] * P["r1"][None]                          # B,k,d
        a1 = xr @ P["W1"]                                            # B,k,H
        z1 = a1 * P["s1"] + P["b1"]
        h1 = np.maximum(z1, 0)
        if train and self.p > 0:
            m1 = (self.rng.random(h1.shape) >= self.p).astype(np.float32) / (1 - self.p)
            h1 = h1 * m1
        else:
            m1 = None
        h1r = h1 * P["r2"]
        a2 = h1r @ P["W2"]
        z2 = a2 * P["s2"] + P["b2"]
        h2 = np.maximum(z2, 0)
        if train and self.p > 0:
            m2 = (self.rng.random(h2.shape) >= self.p).astype(np.float32) / (1 - self.p)
            h2 = h2 * m2
        else:
            m2 = None
        h2r = h2 * P["r3"]
        a3 = h2r @ P["W3"]
        z3 = a3 * P["s3"] + P["b3"]
        c.update(x=x, xr=xr, a1=a1, z1=z1, h1=h1, m1=m1, h1r=h1r, a2=a2, z2=z2, h2=h2, m2=m2, h2r=h2r, a3=a3)
        xhat = None
        if self.recon:
            hm = h2.mean(1)
            xhat = hm @ P["Wr"] + P["br"]
            c["hm"] = hm
        return z3, xhat, c

    def _backward(self, c, dz3, dhm):
        """Gradients of all parameters given dL/dlogits (B,k,C) and dL/d(mean hidden) (B,H)."""
        P, k = self.P, self.k
        G = {}
        G["b3"] = dz3.sum(0)
        G["s3"] = (c["a3"] * dz3).sum(0)
        da3 = dz3 * P["s3"]
        G["W3"] = np.einsum("bkh,bkc->hc", c["h2r"], da3)
        dh2r = da3 @ P["W3"].T
        G["r3"] = (c["h2"] * dh2r).sum(0)
        dh2 = dh2r * P["r3"]
        if dhm is not None:
            dh2 = dh2 + dhm[:, None, :] / k
        if c["m2"] is not None:
            dh2 = dh2 * c["m2"]
        dz2 = dh2 * (c["z2"] > 0)
        G["b2"] = dz2.sum(0)
        G["s2"] = (c["a2"] * dz2).sum(0)
        da2 = dz2 * P["s2"]
        G["W2"] = np.einsum("bkh,bkj->hj", c["h1r"], da2)
        dh1r = da2 @ P["W2"].T
        G["r2"] = (c["h1"] * dh1r).sum(0)
        dh1 = dh1r * P["r2"]
        if c["m1"] is not None:
            dh1 = dh1 * c["m1"]
        dz1 = dh1 * (c["z1"] > 0)
        G["b1"] = dz1.sum(0)
        G["s1"] = (c["a1"] * dz1).sum(0)
        da1 = dz1 * P["s1"]
        G["W1"] = np.einsum("bkd,bkh->dh", c["xr"], da1)
        dxr = da1 @ P["W1"].T
        G["r1"] = (c["x"][:, None, :] * dxr).sum(0)
        return G

    def _loss_grad(self, x_in, x_true, mask, Y, w):
        """Classification on the clean batch; reconstruction of masked entries on a second,
        masked pass through the shared trunk (the classifier never sees masked inputs)."""
        P, k = self.P, self.k
        z3, _, c = self._forward(x_true, True)
        p = _softmax(z3)                                             # B,k,C
        pq = np.power(np.clip(p, 1e-7, 1), self.q)
        Yk = Y[:, None, :]
        lrow = (Yk * (1 - pq) / self.q).sum(-1)                      # B,k
        wn = (w / w.sum())[:, None] / k
        loss = float((lrow * wn).sum())
        g = -Yk * pq / np.clip(p, 1e-7, 1)
        dz3 = p * (g - (g * p).sum(-1, keepdims=True)) * wn[:, :, None]
        G = self._backward(c, dz3, None)
        G["Wr"] = np.zeros_like(P["Wr"]); G["br"] = np.zeros_like(P["br"])
        rec = 0.0
        if self.recon:
            _, xhat, c2 = self._forward(x_in, True)
            diff = (xhat - x_true) * mask
            nm = max(float(mask.sum()), 1.0)
            rec = float((diff ** 2).sum() / nm)
            dxhat = 2 * diff / nm * self.wrec
            Gr = self._backward(c2, np.zeros_like(z3), dxhat @ P["Wr"].T)
            for n_ in Gr:
                G[n_] = G[n_] + Gr[n_]
            G["Wr"] = c2["hm"].T @ dxhat
            G["br"] = dxhat.sum(0)
            loss += self.wrec * rec
        return loss, rec, G

    def _step(self, G, clip=5.0):
        norm = np.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
        scale = min(1.0, clip / (norm + 1e-12))
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for n, g in G.items():
            g = g * scale
            self.m[n] = b1 * self.m[n] + (1 - b1) * g
            self.v[n] = b2 * self.v[n] + (1 - b2) * g * g
            mh = self.m[n] / (1 - b1 ** self.t)
            vh = self.v[n] / (1 - b2 ** self.t)
            upd = mh / (np.sqrt(vh) + eps)
            if n.startswith("W"):
                upd = upd + self.wd * self.P[n]
            self.P[n] -= (self.lr * upd).astype(np.float32)

    # ------------------------------------------------------------------ API ---
    def fit(self, X, Y, w, Xv, Yv, wv, epochs=25, batch=2048, patience=5, log=None):
        X, Xv = X.astype(np.float32), Xv.astype(np.float32)
        Y, Yv = Y.astype(np.float32), Yv.astype(np.float32)
        best, best_P, bad, hist = np.inf, None, 0, []
        n = len(X)
        for ep in range(epochs):
            idx = self.rng.permutation(n)
            tl, tr, nb = 0.0, 0.0, 0
            for s in range(0, n, batch):
                b = idx[s:s + batch]
                xb = X[b]
                if self.recon:
                    mk = (self.rng.random(xb.shape) < self.mask_rate).astype(np.float32)
                    xin = xb * (1 - mk)
                else:
                    mk = np.zeros_like(xb); xin = xb
                loss, rec, G = self._loss_grad(xin, xb, mk, Y[b], w[b])
                self._step(G)
                tl += loss; tr += rec; nb += 1
            vl = self.val_loss(Xv, Yv, wv)
            hist.append({"epoch": ep + 1, "train_loss": tl / nb, "train_recon": tr / nb, "val_loss": vl})
            if log:
                log(f"epoch {ep + 1}: train {tl / nb:.4f} (recon {tr / nb:.4f}) val {vl:.4f}")
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_P = {n_: v.copy() for n_, v in self.P.items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_P is not None:
            self.P = best_P
        return hist

    def member_proba(self, X, batch=65536):
        out = []
        for s in range(0, len(X), batch):
            z, _, _ = self._forward(X[s:s + batch].astype(np.float32), False)
            out.append(_softmax(z))
        return np.concatenate(out) if out else np.zeros((0, self.k, self.C), np.float32)

    def val_loss(self, Xv, Yv, wv):
        p = self.member_proba(Xv).mean(1)
        ce = -(Yv * np.log(np.clip(p, 1e-7, 1))).sum(1)
        return float((ce * wv).sum() / wv.sum())

    def fit_temperature(self, Xv, Yv):
        lp = np.log(np.clip(self.member_proba(Xv).mean(1), 1e-7, 1))

        def nll(T):
            return float(-(Yv * np.log(np.clip(_softmax(lp / T), 1e-7, 1))).sum(1).mean())
        self.T = float(minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded").x)
        return self.T

    def predict_proba(self, X):
        """Calibrated ensemble probabilities and the member disagreement (mean pairwise TV distance)."""
        pm = self.member_proba(X)
        p = _softmax(np.log(np.clip(pm.mean(1), 1e-7, 1)) / self.T)
        spread = np.abs(pm - pm.mean(1, keepdims=True)).sum(-1).mean(1) / 2
        return p.astype(np.float32), spread.astype(np.float32)

    def save(self, path):
        st = {k_: v for k_, v in self.__dict__.items() if k_ not in ("m", "v", "rng")}
        with open(path, "wb") as fh:
            pickle.dump(st, fh)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            st = pickle.load(fh)
        o = cls.__new__(cls)
        o.__dict__.update(st)
        o.rng = np.random.default_rng(0)
        return o
