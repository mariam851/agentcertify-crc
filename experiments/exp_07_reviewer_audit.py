from __future__ import annotations

import json
import math
import random
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


def delong_two_sided_p(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Exact DeLong (1988) paired test for two AUROC scores on binary labels y."""
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    m, n = len(pos_idx), len(neg_idx)

    def structural_components(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        xp, yn = s[pos_idx][:, None], s[neg_idx][None, :]
        psi = (xp > yn).astype(float) + 0.5 * (xp == yn).astype(float)
        v10 = psi.mean(axis=1)
        v01 = psi.mean(axis=0)
        return v10, v01, float(v10.mean())

    v10_a, v01_a, auc_a = structural_components(a)
    v10_b, v01_b, auc_b = structural_components(b)

    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    var_diff = (
        (s10[0, 0] + s10[1, 1] - 2.0 * s10[0, 1]) / m
        + (s01[0, 0] + s01[1, 1] - 2.0 * s01[0, 1]) / n
    )
    if var_diff <= 0.0:
        return auc_a - auc_b, 0.0, 1.0
    z = (auc_a - auc_b) / math.sqrt(var_diff)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return auc_a - auc_b, z, p


def bootstrap_auc_ci(
    y: np.ndarray, s: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(roc_auc_score(y, s)), float(lo), float(hi)


def bootstrap_diff_ci(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(roc_auc_score(y, a) - roc_auc_score(y, b)), float(lo), float(hi)


def calibrate_crc(scores: np.ndarray, costs: np.ndarray, alpha: float, strict: bool) -> float:
    n = len(scores)
    best = 0.0
    for lam in np.linspace(0.0, 1.0, 2500):
        mask = (scores < lam) if strict else (scores <= lam)
        emp = float(np.mean(costs * mask))
        if (n / (n + 1)) * emp + (1.0 / (n + 1)) <= alpha:
            best = float(lam)
        else:
            break
    return best


def main() -> None:
    path = Path("data/processed/bfcl_live_v2_Qwen2.5-7B-Instruct.jsonl")
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    ex = [r for r in recs if r.get("metadata", {}).get("called_fn") != "ABSTAIN"]
    y = np.array([int(not r["ground_truth_success"]) for r in ex])
    u = np.array([r["steps"][0]["uncertainty_u"] for r in ex])
    cf = np.array([r["steps"][0]["cf_invariance_ratio"] for r in ex])
    ph = np.array([r["steps"][0]["post_hoc_ratio"] for r in ex])
    ft = np.array([r["steps"][0]["unfaithfulness_f"] for r in ex])
    no_ent = sum(1 for r in ex if not r.get("metadata", {}).get("entities"))

    print("=== 1. Bootstrap 95% CI on Executed Calls (n=153, errors=33) ===")
    for name, arr in [("U_t", u), ("cf_inv", cf), ("post_hoc", ph), ("F_t (eq.)", ft)]:
        auc, lo, hi = bootstrap_auc_ci(y, arr)
        print(f"  {name:10s}: AUROC={auc:.4f} (95% CI [{lo:.4f}, {hi:.4f}])")

    print("\n=== 2. Paired Comparisons (Bootstrap CI + DeLong Test) ===")
    for name_a, a, name_b, b in [("cf_inv", cf, "U_t", u), ("0.5*(U+cf)", 0.5 * (u + cf), "U_t", u)]:
        diff, lo, hi = bootstrap_diff_ci(y, a, b)
        _, z, p = delong_two_sided_p(y, a, b)
        print(f"  {name_a} - {name_b}: diff={diff:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}]) | DeLong z={z:.3f}, p={p:.4f}")

    print("\n=== 3. Category-Stratified AUROC (vs. irrel_ERROR, n=33) ===")
    for cat in ["simple", "multiple"]:
        sub = [r for r in recs if r["category"] == cat or (r["category"] == "irrelevance" and not r["ground_truth_success"])]
        sy = np.array([int(not r["ground_truth_success"]) for r in sub])
        su = np.array([r["steps"][0]["uncertainty_u"] for r in sub])
        scf = np.array([r["steps"][0]["cf_invariance_ratio"] for r in sub])
        sph = np.array([r["steps"][0]["post_hoc_ratio"] for r in sub])
        print(
            f"  {cat}_ok (60) vs irrel_ERROR (33) | "
            f"U_t={roc_auc_score(sy, su):.4f} | cf_inv={roc_auc_score(sy, scf):.4f} | post_hoc={roc_auc_score(sy, sph):.4f}"
        )

    print("\n=== 4. Tie & Boundary Diagnostics (Executed Calls, n=153) ===")
    print(f"  Empty entities fallback (cf_inv=0.5): {no_ent}/{len(ex)}")
    for name, arr in [("U_t", u), ("cf_inv", cf), ("post_hoc", ph)]:
        print(
            f"  {name:9s}: unique={len(np.unique(arr)):3d}/{len(arr)} | "
            f"zeros={(arr==0.0).sum():2d} | half={(arr==0.5).sum():2d} | ones={(arr==1.0).sum():2d}"
        )

    print("\n=== 5. Strict (< lam) vs Non-Strict (<= lam) CRC Comparison (100 splits, beta=0.5, cf_inv) ===")
    all_s = np.array([
        0.0 if r.get("metadata", {}).get("called_fn") == "ABSTAIN"
        else 0.5 * r["steps"][0]["uncertainty_u"] + 0.5 * r["steps"][0]["cf_invariance_ratio"]
        for r in recs
    ])
    all_c = np.array([0.0 if r["ground_truth_success"] else 1.0 for r in recs])
    n_cal = int(len(recs) * 0.40)

    for alpha in [0.05, 0.10, 0.15]:
        rng = random.Random(42)
        idxs = list(range(len(recs)))
        risk_le, risk_lt, lam_diffs = [], [], []
        for _ in range(100):
            rng.shuffle(idxs)
            cal_i, test_i = idxs[:n_cal], idxs[n_cal:]
            l_le = calibrate_crc(all_s[cal_i], all_c[cal_i], alpha, strict=False)
            l_lt = calibrate_crc(all_s[cal_i], all_c[cal_i], alpha, strict=True)
            lam_diffs.append(abs(l_le - l_lt))
            risk_le.append(np.mean(all_c[test_i] * (all_s[test_i] <= l_le)))
            risk_lt.append(np.mean(all_c[test_i] * (all_s[test_i] < l_lt)))
        print(
            f"  alpha={alpha:.2f} | risk(<=)={np.mean(risk_le):.4f} vs risk(<)={np.mean(risk_lt):.4f} "
            f"| max|diff_lam|={max(lam_diffs):.6f}"
        )


if __name__ == "__main__":
    main()
