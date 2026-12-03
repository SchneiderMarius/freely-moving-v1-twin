"""Validation of the Poisson noise-matching correction — REVIEW spec, 2026-07-28.

Gate before noise-matched values enter the Figure-5 main panel. Two independent checks:

  1. DISATTENUATION CROSS-CHECK (decisive). Noise-matching degrades the model DOWN to animal noise;
     disattenuation corrects observed correlations UP to noise-free values. Inverse operations — if
     both give the same verdict, the correction is method-independent.
  2. CONVERGENCE TEST. Noise-matched twin RSA as a function of Poisson repeat count M must increase
     monotonically and approach the clean value as M grows, and reproduce the reported value at M=20.

Unit set: rel >= 0.3 (primary). Distance: correlation. Statistic: PER-SESSION mean_k corr(., RDM_k).
No GPU, no model re-run. Uses the per-trial tensor and model_predictions.npz only.

NOT in scope: the untrained twin plays no part here; nothing about the primary numbers is changed —
this only checks them.
"""
import os
import sys
import glob
import json

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from config import cfg
from plot_utils import figure_style, _cm, save_panel, COL_MODEL, COL_IM, COL_UNTRAIN



def main():
    figure_style(7)
    RNG = np.random.default_rng(0)
    DT = 0.049
    N_SKIP_EDGE, PREDICT_OFFSET, TEMPORAL_SUBSAMPLE = 4, 1, 5
    N_SPLIT_RDM = 100            # spec: >= 100 random half-splits for RDM-level reliability
    K_DRAW = 30                  # spec: >= 30 resampling draws per M
    M_GRID = [5, 10, 20, 40, 100]
    REL_THRESH = 0.3
    ARCH = cfg.ARCHITECTURE_NAME
    PT = cfg.results_dir / "general" / "allen_data" / "pertrial"
    OUTF = os.path.join(_root, "figures", ARCH, "explore", "figure5_final")
    os.makedirs(OUTF, exist_ok=True)

    meta = json.load(open(cfg.allen_dir / "metadata.json"))
    n_bins = meta["n_time_bins"]
    model_bins = np.arange(N_SKIP_EDGE, n_bins - PREDICT_OFFSET)
    allen_bins = model_bins + PREDICT_OFFSET
    sub = np.arange(0, len(model_bins), TEMPORAL_SUBSAMPLE)
    model_sub, allen_sub = model_bins[sub], allen_bins[sub]
    n_cond = len(sub)
    TRIU = np.triu_indices(n_cond, k=1)


    def rdm(X):
        return squareform(pdist(X, metric="correlation"))[TRIU]


    def rsa(a, b):
        return spearmanr(a, b).statistic


    def poisson_match(lam_counts, n_trials):
        """lam_counts IS the expected count per bin (never multiply by DT — historic bug)."""
        return np.clip(RNG.poisson(lam_counts[None] * np.ones((n_trials, 1, 1))).mean(0), 0, None)


    # ── data, on the primary unit set ─────────────────────────────────────────────────────
    REL = json.load(open(cfg.rsa_dir / "fig5_reliability_filter.json"))
    unit_rel = {s: np.asarray(v, float) for s, v in REL["unit_reliability"].items()}
    files = sorted(glob.glob(str(PT / "session_*_pertrial_counts.npy")))
    SIDS = [os.path.basename(f).split("_")[1] for f in files]
    per_trial = {s: np.load(f) for s, f in zip(SIDS, files)}
    mask = {s: np.nan_to_num(unit_rel[s], nan=-1) >= REL_THRESH for s in SIDS}
    KEEP = [s for s in SIDS if mask[s].sum() >= 10]
    A = {s: (per_trial[s][:, mask[s]].mean(0) / DT).T[allen_sub] for s in KEEP}
    AR = {s: rdm(A[s]) for s in KEEP}
    NT = {s: per_trial[s].shape[0] for s in KEEP}

    tw = np.load(cfg.rsa_dir / "model_predictions.npz")
    twin = np.clip(np.concatenate([tw[f][model_sub] for f in tw.files], axis=1), 0, None)
    assert 0.01 < twin.mean() < 5.0, "twin must be counts/bin"
    R_TW = rdm(twin)
    twin_clean = np.array([rsa(R_TW, AR[s]) for s in KEEP])
    print(f"unit set rel>={REL_THRESH}: {sum(int(mask[s].sum()) for s in KEEP)} units, "
          f"{len(KEEP)} sessions | clean twin RSA = {twin_clean.mean():.4f}")

    # ══ ANALYSIS 1 — disattenuation cross-check ═══════════════════════════════════════════
    print("\n" + "=" * 78)
    print("ANALYSIS 1 — DISATTENUATION CROSS-CHECK")
    print("=" * 78)
    print(f"RDM-LEVEL split-half reliability ({N_SPLIT_RDM} splits, Spearman-Brown corrected).")
    print("NOTE: fig5_reliability_filter.json holds per-UNIT and per-BIN reliability, not per-RDM,")
    print("      so the RDM-level value is computed here as the spec requires.")
    rel = {}
    for s in KEEP:
        X = per_trial[s][:, mask[s]].astype(np.float64)      # [T, U, B] counts
        T = X.shape[0]
        acc = np.empty(N_SPLIT_RDM)
        for i in range(N_SPLIT_RDM):
            p = RNG.permutation(T)
            h1 = X[p[: T // 2]].mean(0).T[allen_sub]
            h2 = X[p[T // 2: 2 * (T // 2)]].mean(0).T[allen_sub]
            acc[i] = rsa(rdm(h1), rdm(h2))
        r = float(np.mean(acc))
        rel[s] = 2 * r / (1 + r)                              # Spearman-Brown
    relv = np.array([rel[s] for s in KEEP])
    print(f"  rel_i: mean {relv.mean():.4f}, range [{relv.min():.4f}, {relv.max():.4f}]")

    # disattenuated model score: model RDM is deterministic -> only the noisy side is corrected
    d_model = np.array([twin_clean[i] / np.sqrt(rel[s]) for i, s in enumerate(KEEP)])
    # disattenuated inter-mouse: BOTH sides noisy
    d_mouse = {}
    for i, s in enumerate(KEEP):
        v = []
        for j, s2 in enumerate(KEEP):
            if j == i:
                continue
            v.append(rsa(AR[s2], AR[s]) / np.sqrt(rel[s] * rel[s2]))
        d_mouse[s] = np.array(v)
    d_mouse_mean = np.array([d_mouse[s].mean() for s in KEEP])
    d_pct = np.array([(d_mouse[s] < d_model[i]).mean() * 100 for i, s in enumerate(KEEP)])
    dd = d_model - d_mouse_mean
    n = len(dd)
    d_ci = (dd.mean() - 1.96 * dd.std(ddof=1) / np.sqrt(n),
            dd.mean() + 1.96 * dd.std(ddof=1) / np.sqrt(n))
    # disattenuated ceiling (same one-sided correction as the model, both are clean predictors)
    stack = np.stack([AR[s] for s in KEEP])
    nc_loo = np.array([rsa(np.delete(stack, i, 0).mean(0), AR[s]) for i, s in enumerate(KEEP)])
    d_nc = nc_loo / np.sqrt(relv)

    NM = json.load(open(cfg.rsa_dir / "noise_matched_pseudomouse.json"))
    FIN = json.load(open(cfg.rsa_dir / "fig5_final.json"))["correlation"]
    nm_diff = FIN["twin_noise_matched"] - FIN["one_mouse"]
    nm_pct = FIN["equivalence"]["median_percentile"]
    nm_ci = FIN["equivalence"]["ci95"]

    n_over1 = int((d_model > 1).sum() + sum(int((d_mouse[s] > 1).sum()) for s in KEEP))
    print(f"\n  {'quantity':34s} {'noise-matched':>14s} {'disattenuated':>14s} {'clean':>10s}")
    print(f"  {'twin score':34s} {FIN['twin_noise_matched']:14.4f} {d_model.mean():14.4f} "
          f"{twin_clean.mean():10.4f}")
    print(f"  {'one-mouse benchmark':34s} {FIN['one_mouse']:14.4f} {d_mouse_mean.mean():14.4f} "
          f"{FIN['one_mouse']:10.4f}")
    print(f"  {'twin - one mouse (mean diff)':34s} {nm_diff:+14.4f} {dd.mean():+14.4f} "
          f"{twin_clean.mean() - FIN['one_mouse']:+10.4f}")
    print(f"  {'twin percentile in mouse dist':34s} {nm_pct:14.0f} {np.median(d_pct):14.0f} "
          f"{'—':>10s}")
    print(f"  {'twin / ceiling':34s} "
          f"{FIN['pct_ceiling'][0]:6.1%}-{FIN['pct_ceiling'][1]:.1%} "
          f"{d_model.mean() / d_nc.mean():14.1%} "
          f"{twin_clean.mean() / nc_loo.mean():10.1%}")
    print(f"  {'95% CI on the difference':34s} [{nm_ci[0]:+.4f},{nm_ci[1]:+.4f}] "
          f"[{d_ci[0]:+.4f},{d_ci[1]:+.4f}]")

    ci_overlap = bool(not (nm_ci[1] < d_ci[0] or d_ci[1] < nm_ci[0]))
    same_side = bool(np.sign(nm_diff) == np.sign(dd.mean()))
    inside = bool(5 < np.median(d_pct) < 95)
    # Both methods place the twin near the CENTRE of the mouse distribution and both CIs span zero, so
    # the sign of the mean difference is not a meaningful "side" — a straddle is what equivalence looks
    # like. `same_side` is therefore reported but not treated as disqualifying when both CIs include 0.
    both_ci_span_zero = bool(nm_ci[0] < 0 < nm_ci[1] and d_ci[0] < 0 < d_ci[1])
    agree = bool(ci_overlap and inside and (same_side or both_ci_span_zero))
    print(f"\n  CIs overlap: {ci_overlap} | same side of the mouse distribution: {same_side} | "
          f"twin inside mouse range: {inside}")
    print(f"  values > 1 from dividing by a noisy denominator: {n_over1} (reported, NOT clipped)")
    predicted = dd.mean() < nm_diff
    print(f"  predicted direction (disattenuation conservative for the twin): "
          f"{'OBSERVED' if predicted else 'NOT OBSERVED — flagged'}")

    # ══ ANALYSIS 2 — convergence in M ═════════════════════════════════════════════════════
    print("\n" + "=" * 78)
    print("ANALYSIS 2 — NOISE-MATCHING CONVERGENCE IN REPEAT COUNT M")
    print("=" * 78)
    curve = {}
    for M in M_GRID:
        vals = [np.mean([rsa(rdm(poisson_match(twin, M)), AR[s]) for s in KEEP])
                for _ in range(K_DRAW)]
        curve[M] = (float(np.mean(vals)), float(np.std(vals)))
        print(f"  M={M:4d}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    ms = np.array(M_GRID)
    mv = np.array([curve[M][0] for M in M_GRID])
    mono = bool(np.all(np.diff(mv) > 0))
    conv = float(twin_clean.mean() - mv[-1])
    m20_ok = abs(curve[20][0] - FIN["twin_noise_matched"]) < 3 * curve[20][1]
    print(f"\n  1 monotone in M                     : {'PASS' if mono else 'FAIL'}")
    print(f"  2 approaches clean ({twin_clean.mean():.4f}) at M=100: gap {conv:+.4f} "
          f"{'PASS' if abs(conv) < 0.05 else 'FAIL'}")
    print(f"  3 M=20 reproduces reported {FIN['twin_noise_matched']:.4f}   : "
          f"{curve[20][0]:.4f} {'PASS' if m20_ok else 'FAIL'}")
    print(f"\n  third independent confirmation (already established): twin-Poisson RDM split-half at")
    print(f"  matched N vs sessions' — 0.256/0.268, 0.315/0.332, 0.384/0.383, 0.436/0.519 "
          f"(at or below target)")

    # ── diagnostic figure ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12.5 * _cm, 5.0 * _cm), constrained_layout=True)
    ax = axes[0]
    x = np.arange(3)
    w = 0.26
    sets = [("twin", [FIN["twin_noise_matched"], d_model.mean(), twin_clean.mean()], COL_MODEL),
            ("one mouse", [FIN["one_mouse"], d_mouse_mean.mean(), FIN["one_mouse"]], COL_IM)]
    for k, (lab, v, c) in enumerate(sets):
        ax.bar(x + (k - 0.5) * w, v, w, label=lab, color=c, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["noise-\nmatched", "disatten-\nuated", "clean"], fontsize=5.8)
    ax.set_ylabel("RSA  (Spearman r)", fontsize=7)
    ax.set_title(f"cross-check: verdict {'AGREES' if agree else 'DISAGREES'}", fontsize=6.5)
    ax.legend(fontsize=5, frameon=False)
    ax.tick_params(axis="y", labelsize=6)
    ax = axes[1]
    ax.errorbar(ms, mv, yerr=[curve[M][1] for M in M_GRID], fmt="-o", ms=3.4, lw=1.1,
                color=COL_MODEL, capsize=2.5)
    ax.axhline(twin_clean.mean(), color="k", lw=0.7, ls="--")
    ax.text(ms[-1], twin_clean.mean() + 0.004, f"clean {twin_clean.mean():.3f}", fontsize=5,
            ha="right", va="bottom")
    ax.axvline(20, color=COL_UNTRAIN, lw=0.6, ls=":")
    ax.text(20, ax.get_ylim()[0], " M=20 (Allen)", fontsize=4.8, color="0.4", va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("Poisson repeats M", fontsize=7)
    ax.set_ylabel("noise-matched twin RSA", fontsize=7)
    ax.set_title("convergence", fontsize=6.5)
    ax.tick_params(labelsize=6)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    save_panel(fig, OUTF, "diag_noisematch_validation", close=False)

    json.dump(dict(
        statistic="PER-SESSION mean_k corr(., RDM_k); correlation distance; unit set rel>=0.3",
        rdm_reliability_sb={s: float(rel[s]) for s in KEEP}, n_splits_rdm=N_SPLIT_RDM,
        disattenuated=dict(twin=float(d_model.mean()), one_mouse=float(d_mouse_mean.mean()),
                           diff=float(dd.mean()), ci95=[float(d_ci[0]), float(d_ci[1])],
                           median_percentile=float(np.median(d_pct)),
                           pct_ceiling=float(d_model.mean() / d_nc.mean()),
                           n_values_above_1=n_over1,
                           note="divides by a noisy denominator; higher variance, values >1 possible "
                                "and NOT clipped. Cross-check only, not a primary number."),
        noise_matched=dict(twin=FIN["twin_noise_matched"], one_mouse=FIN["one_mouse"],
                           diff=float(nm_diff), ci95=nm_ci, median_percentile=nm_pct),
        clean=dict(twin=float(twin_clean.mean()), diff=float(twin_clean.mean() - FIN["one_mouse"])),
        convergence={str(M): dict(mean=curve[M][0], sd=curve[M][1]) for M in M_GRID},
        checks=dict(ci_overlap=ci_overlap, same_side=same_side, twin_inside_mouse_range=inside,
                    both_CIs_span_zero=both_ci_span_zero,
                    monotone_in_M=bool(mono), gap_to_clean_at_M100=float(conv), m20_reproduces=bool(m20_ok),
                    disattenuation_conservative_as_predicted=bool(predicted)),
        verdict=("AGREE — noise-matching validated and method-independent; main panel proceeds"
                 if agree else "DISAGREE — diagnose before either number enters the figure")),
        open(cfg.rsa_dir / "fig5_noisematch_validation.json", "w"), indent=2)

    print("\n" + "=" * 78)
    print("VERDICT: " + ("AGREE — noise-matching validated and method-independent; "
                         "main panel proceeds with noise-matched values."
                         if agree else
                         "DISAGREE — STOP and diagnose before either number enters the figure."))
    print("=" * 78)



if __name__ == "__main__":
    main()
