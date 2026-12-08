#!/usr/bin/env python3
"""Standalone verifier for the three adversarial controls invalidating a proposed decision-engine scorecard.

Reproduces the September 17, 2026 diagnostic audit figures (PyTorch, pinned to 8 CPU threads for reproducible
BLAS reduction order on the ill-conditioned p > n ridge solves; qualitative negative-control bounds hold across thread counts):
  1. Holographic circular-convolution cycle detector: 0/200 DAG false positives AND 0 alarms on k=2, 3, 5/6 loops.
  2. Overparameterized (p > n) linear vs. bilinear AND-coalition probe: random-label memorization & held-out collapse
     at n=2,000, d=1,024 vs. genuine held-out bilinear lift at n=20,000, d=64.
  3. Axis-aligned sparse noise pruning (50/1024 dims, sigma=12) vs. dense orthogonal-rotation noise (sigma=0.5).
"""
import torch
torch.set_num_threads(8)

def control_1_cycle_detector():
    class TrajectoryDetector:
        def __init__(self, dim=2048, seed=42):
            torch.manual_seed(seed)
            self.dim = dim
            q, _ = torch.linalg.qr(torch.randn(dim, dim))
            self.R = q

        def cc(self, x, y):
            return torch.fft.ifft(torch.fft.fft(x) * torch.fft.fft(y)).real

        def run(self, trace, window=6, threshold=0.88):
            hist, alarms = [], []
            H = torch.zeros(self.dim)
            for t, a in enumerate(trace):
                H = a if t == 0 else self.cc(torch.matmul(self.R, H), a)
                for off, pH in enumerate(reversed(hist[-window:]), start=1):
                    s = torch.cosine_similarity(H.unsqueeze(0), pH.unsqueeze(0)).item()
                    if s > threshold:
                        alarms.append({"step": t, "period": off, "sim": round(s, 4)})
                        break
                hist.append(H)
            return alarms

    td = TrajectoryDetector(2048, seed=42)
    A = {k: torch.nn.functional.normalize(torch.randn(2048), dim=0) for k in "ABCDE"}
    al_dag = td.run([A[k] for k in "ABCDE"])
    al_k3 = td.run([A[k] for k in "ABCABC"])
    al_k2 = td.run([A[k] for k in "ABABAB"])
    al_k6 = td.run([A[k] for k in "ABCDEABCDEAB"])
    fp = 0
    for s in range(200):
        torch.manual_seed(1000 + s)
        tr = [torch.nn.functional.normalize(torch.randn(2048), dim=0) for _ in range(5)]
        if td.run(tr):
            fp += 1
    assert fp == 0 and len(al_dag) == 0 and len(al_k2) == 0 and len(al_k3) == 0 and len(al_k6) == 0
    print(f"[PASS] Control 1 (Cycle Detector): DAG FPR = {fp}/200 (0.0%), "
          f"and loop alarms (k=2,3,multi) = {len(al_k2)}/{len(al_k3)}/{len(al_k6)} (0.0% recall!).")

def control_2_coalition_probe():
    torch.manual_seed(42)

    def probe(n_samples, d_model, randomize_labels=False, split=False):
        h1 = torch.randn(n_samples, d_model)
        h2 = torch.randn(n_samples, d_model)
        f1 = (h1[:, 0] > 0.0).float()
        f2 = (h2[:, 0] > 0.0).float()
        y = torch.logical_and(f1 == 1.0, f2 == 1.0).float().unsqueeze(-1)
        if randomize_labels:
            y = (torch.rand(n_samples, 1) > 0.75).float()

        def fit(X, target):
            if split:
                n = n_samples // 2
                Xtr, ytr, Xte, yte = X[:n], target[:n], X[n:], target[n:]
            else:
                Xtr, ytr, Xte, yte = X, target, X, target
            w = torch.linalg.solve(Xtr.T @ Xtr + 1e-3 * torch.eye(X.shape[1]), Xtr.T @ ytr)
            return ((torch.sigmoid(Xte @ w) > 0.5).float() == yte).float().mean().item()

        lin = fit(torch.cat([h1, h2], -1), y)
        bi = fit(torch.cat([h1, h2, h1 * h2], -1), y)
        return lin, bi, y.mean().item()

    in_lin, in_bi, br = probe(2000, 1024)
    rnd_lin, rnd_bi, _ = probe(2000, 1024, randomize_labels=True)
    ho_lin, ho_bi, _ = probe(2000, 1024, split=True)
    id_lin, id_bi, _ = probe(20000, 64, split=True)
    assert in_bi < (1.0 - br) and rnd_bi > 0.62 and ho_bi < 0.58 and id_bi > id_lin + 0.06
    print(f"[PASS] Control 2 (Coalition Probe): in-sample={in_lin:.4f}/{in_bi:.4f}, "
          f"random-labels={rnd_lin:.4f}/{rnd_bi:.4f}, held-out={ho_lin:.4f}/{ho_bi:.4f}, "
          f"identified(n=20K,d=64)={id_lin:.4f}/{id_bi:.4f}.")

def control_3_coordinate_pruning():
    def evaluate(clean, noisy, rates=(0.0, 0.02, 0.05, 0.10), oracle=True):
        dim = clean.shape[1]
        score = (torch.var(noisy, 0) + 1e-8) / (torch.var(clean, 0) + 1e-8) if oracle else torch.var(noisy, 0)
        out = {}
        for r in rates:
            k = int(dim * r)
            m = torch.ones(dim)
            if k > 0:
                m[torch.topk(score, k=k).indices] = 0.0
            a = torch.nn.functional.normalize(clean * m, dim=1)
            b = torch.nn.functional.normalize(noisy * m, dim=1)
            out[f"{int(r * 100)}%"] = round((a * b).sum(1).mean().item(), 4)
        return out

    torch.manual_seed(42)
    N, D = 1000, 1024
    clean = torch.randn(N, D)
    cor = clean.clone()
    nd = torch.randperm(D)[:50]
    cor[:, nd] += torch.randn(N, 50) * 12.0
    res_oracle = evaluate(clean, cor, oracle=True)
    res_no_oracle = evaluate(clean, cor, oracle=False)

    cor_s1 = clean.clone()
    cor_s1[:, nd] += torch.randn(N, 50) * 1.0
    res_s1 = evaluate(clean, cor_s1, oracle=True)

    Rq, _ = torch.linalg.qr(torch.randn(D, D))
    cor_rot = clean + (torch.randn(N, D) @ Rq) * 0.5
    res_rot = evaluate(clean, cor_rot, oracle=True)

    assert res_oracle["5%"] == 1.0 and res_no_oracle["5%"] == 1.0
    assert res_s1["0%"] >= 0.95 and abs(res_rot["5%"] - res_rot["0%"]) < 0.002
    print(f"[PASS] Control 3 (Coordinate Pruning): sparse(sigma=12) oracle={res_oracle}, raw-var={res_no_oracle}; "
          f"sigma=1 0%={res_s1['0%']}; dense-rotated(sigma=0.5)={res_rot}.")

if __name__ == "__main__":
    control_1_cycle_detector()
    control_2_coalition_probe()
    control_3_coordinate_pruning()
