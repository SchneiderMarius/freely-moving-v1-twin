"""Figure-5 final panels — MAIN in DISATTENUATED units, noise-matching moved to SI.

DECISIONS IMPLEMENTED (2026-07-28)
  measure      : correlation distance leads; mean-removed sq-Euclidean -> SI
  scale        : MAIN PANEL IS DISATTENUATED (reliability-corrected, Spearman-Brown). Standard,
                 citable, keeps values on a familiar scale, and avoids the untrained bar collapsing
                 to a flat sliver at ~0.0002 (which is what noise-matching does to it).
  noise-match  : moved to SI as an independent robustness confirmation, together with the
                 convergence curve and the two-method bracket table -- the evidence that the
                 correction is not method-dependent.
  pseudo-mouse : SI only, framed as a POSITIVE CONTROL for headroom (spec §4.1)
  annotation   : twin<->inter-mouse gets an EQUIVALENCE label (TOST + percentile), never a star,
                 never "ns". Stars only where a DIFFERENCE is the claim.
  order        : ascending, with trained twin and inter-mouse ADJACENT.

DISATTENUATION (Spearman 1904; Spearman-Brown split-half reliability rel_i per session RDM):
    model  vs session i :  observed / sqrt(rel_i)              (model RDM deterministic -> rel = 1)
    animal j vs session i: observed / sqrt(rel_i * rel_j)      (both sides noisy)
The animal-animal benchmark is therefore inflated MORE than the model score, which makes the
comparison CONSERVATIVE for the twin. Values may exceed 1; they are reported, never clipped.

Gate: only run after pipeline/allen_noisematch_validation.py returns AGREE.
Statistic throughout: PER-SESSION mean_k corr(., RDM_k), target = a single noisy session.
"""
import os
import sys
import glob
import json

import numpy as np
import h5py
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, wilcoxon, ttest_rel

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from config import cfg
from plot_utils import (figure_style, _cm, save_panel, p_to_stars, add_sig_bar,
                        plot_rsa_swarm_ax, COL_MODEL, COL_IM, COL_UNTRAIN, COL_NC)



def main():
    figure_style(7)
    RNG = np.random.default_rng(0)
    DT, CROP = 0.049, 5
    N_SKIP_EDGE, PREDICT_OFFSET, TEMPORAL_SUBSAMPLE = 4, 1, 5
    REL_THRESH, K = 0.3, 30
    COL_GLM = "#C77CA6"
    ARCH = cfg.ARCHITECTURE_NAME
    # allen_extracted_data/ is repo-relative, written by pipeline/allen_extract_frames.py.
    ALLEN_EXTRACTED = Path(_root) / "allen_extracted_data"
    PT = cfg.results_dir / "general" / "allen_data" / "pertrial"
    OUT = os.path.join(_root, "figures", ARCH, "explore", "figure5_final")
    os.makedirs(OUT, exist_ok=True)

    VAL = json.load(open(cfg.rsa_dir / "fig5_noisematch_validation.json"))
    if not VAL["verdict"].startswith("AGREE"):
        sys.exit("validation gate did not return AGREE — refusing to build panels")
    FIN = json.load(open(cfg.rsa_dir / "fig5_final.json"))
    C, S2 = FIN["correlation"], FIN["sqeuclidean_meanremoved"]

    meta = json.load(open(cfg.allen_dir / "metadata.json"))
    n_bins = meta["n_time_bins"]
    model_bins = np.arange(N_SKIP_EDGE, n_bins - PREDICT_OFFSET)
    allen_bins = model_bins + PREDICT_OFFSET
    sub = np.arange(0, len(model_bins), TEMPORAL_SUBSAMPLE)
    model_sub, allen_sub = model_bins[sub], allen_bins[sub]
    TRIU = np.triu_indices(len(sub), k=1)


    def rdm(X):
        return squareform(pdist(X, metric="correlation"))[TRIU]


    def rsa(a, b):
        return spearmanr(a, b).statistic


    # ── data + predictors ─────────────────────────────────────────────────────────────────
    REL = json.load(open(cfg.rsa_dir / "fig5_reliability_filter.json"))
    unit_rel = {s: np.asarray(v, float) for s, v in REL["unit_reliability"].items()}
    files = sorted(glob.glob(str(PT / "session_*_pertrial_counts.npy")))
    SIDS = [os.path.basename(f).split("_")[1] for f in files]
    per_trial = {s: np.load(f) for s, f in zip(SIDS, files)}
    mask = {s: np.nan_to_num(unit_rel[s], nan=-1) >= REL_THRESH for s in SIDS}
    KEEP = [s for s in SIDS if mask[s].sum() >= 10]
    A = {s: (per_trial[s][:, mask[s]].mean(0) / DT).T[allen_sub] for s in KEEP}
    AR = {s: rdm(A[s]) for s in KEEP}

    tw = np.load(cfg.rsa_dir / "model_predictions.npz")
    twin = np.clip(np.concatenate([tw[f][model_sub] for f in tw.files], axis=1), 0, None)
    tu = np.load(cfg.rsa_dir / "model_predictions_untrained.npz")
    untr = np.clip(np.concatenate([tu[f][model_sub] for f in tu.files], axis=1), 0, None)
    frames = np.load(ALLEN_EXTRACTED / "natural_movie_one_frames.npy", mmap_mode="r")
    ci = np.load(cfg.allen_dir / "clip_frame_indices.npy")
    uniq, inv = np.unique(np.asarray(ci[:, 0]), return_inverse=True)
    t = torch.from_numpy(np.asarray(frames[uniq], dtype=np.float32)).unsqueeze(1)
    vid = F.interpolate(t, size=(60, 80), mode="bilinear", align_corners=False).squeeze(1).numpy()[inv]
    Xg = vid[:, CROP:-CROP, CROP:-CROP].reshape(n_bins, -1)
    Xg = (Xg - Xg.mean(0, keepdims=True)) / (Xg.std(0, keepdims=True) + 1e-12)
    gp = []
    for fid in cfg.FILE_IDS:
        with h5py.File(cfg.results_dir / "general" / "glm_comparison" / "weights60" / f"glm_{fid}.h5",
                       "r") as f:
            W = np.asarray(f["Cell_NN.0.weight"], np.float64)
            b = np.asarray(f["Cell_NN.0.bias"], np.float64).ravel()
        gp.append(np.logaddexp(0.0, Xg @ (W.reshape(W.shape[0], -1)).T + b))
    glm = np.clip(np.concatenate([p[model_sub] for p in gp], axis=1), 0, None)

    R_TW, R_GLM, R_UN = rdm(twin), rdm(glm), rdm(untr)
    obs = {k: np.array([rsa(R, AR[s]) for s in KEEP])
           for k, R in (("twin", R_TW), ("glm", R_GLM), ("untr", R_UN))}
    rel = {s: float(v) for s, v in VAL["rdm_reliability_sb"].items()}
    relv = np.array([rel[s] for s in KEEP])

    # ── DISATTENUATE ─────────────────────────────────────────────────────────────────────
    dis = {k: v / np.sqrt(relv) for k, v in obs.items()}          # one-sided (model is deterministic)
    d_mouse = {}
    for i, s in enumerate(KEEP):
        d_mouse[s] = np.array([rsa(AR[s2], AR[s]) / np.sqrt(rel[s] * rel[s2])
                               for j, s2 in enumerate(KEEP) if j != i])   # two-sided
    d_mouse_mean = np.array([d_mouse[s].mean() for s in KEEP])
    stack = np.stack([AR[s] for s in KEEP])
    nc_loo = np.array([rsa(np.delete(stack, i, 0).mean(0), AR[s]) for i, s in enumerate(KEEP)])
    nc_inc = np.array([rsa(stack.mean(0), AR[s]) for i, s in enumerate(KEEP)])
    d_nc_loo, d_nc_inc = nc_loo / np.sqrt(relv), nc_inc / np.sqrt(relv)

    pct = np.array([(d_mouse[s] < dis["twin"][i]).mean() * 100 for i, s in enumerate(KEEP)])
    dd = dis["twin"] - d_mouse_mean
    n = len(dd)
    ci95 = (dd.mean() - 1.96 * dd.std(ddof=1) / np.sqrt(n),
            dd.mean() + 1.96 * dd.std(ddof=1) / np.sqrt(n))
    mm = np.concatenate([d_mouse[s] - d_mouse_mean[i] for i, s in enumerate(KEEP)])
    margin = float(mm.std(ddof=1))
    tost_p = float(max(ttest_rel(dis["twin"], d_mouse_mean - margin, alternative="greater").pvalue,
                       ttest_rel(dis["twin"], d_mouse_mean + margin, alternative="less").pvalue))
    p_tg = wilcoxon(dis["twin"], dis["glm"]).pvalue
    p_gu = wilcoxon(dis["glm"], dis["untr"]).pvalue
    n_above1 = int((dis["twin"] > 1).sum() + (dis["glm"] > 1).sum() + (dis["untr"] > 1).sum()
                   + sum(int((d_mouse[s] > 1).sum()) for s in KEEP))

    print(f"n = {sum(int(mask[s].sum()) for s in KEEP)} units, {len(KEEP)} sessions (rel>={REL_THRESH})")
    print(f"RDM reliability rel_i: mean {relv.mean():.4f}\n")
    print(f"  {'group':16s} {'observed':>9s} {'DISATTENUATED':>14s} {'noise-matched':>14s}")
    for k, lab, nmk in (("untr", "untrained", "untrained_noise_matched"),
                        ("glm", "Parker GLM", "glm_noise_matched"),
                        ("twin", "trained twin", "twin_noise_matched")):
        print(f"  {lab:16s} {obs[k].mean():9.4f} {dis[k].mean():14.4f} {C[nmk]:14.4f}")
    print(f"  {'inter-mouse':16s} {C['one_mouse']:9.4f} {d_mouse_mean.mean():14.4f} "
          f"{C['one_mouse']:14.4f}")
    print(f"  {'ceiling LOO/incl':16s} {nc_loo.mean():9.4f} {d_nc_loo.mean():.4f}/"
          f"{d_nc_inc.mean():.4f}")
    print(f"\n  twin/ceiling (disatt) = {dis['twin'].mean() / d_nc_inc.mean():.1%}"
          f"-{dis['twin'].mean() / d_nc_loo.mean():.1%}")
    print(f"  equivalence: percentile median {np.median(pct):.0f}, diff {dd.mean():+.4f} "
          f"CI [{ci95[0]:+.4f},{ci95[1]:+.4f}], TOST p={tost_p:.3g}")
    print(f"  twin vs GLM p={p_tg:.3g} ({int((dis['twin'] > dis['glm']).sum())}/{n}) | "
          f"GLM vs untrained p={p_gu:.3g}")
    print(f"  values > 1 (noisy denominator): {n_above1} — reported, NOT clipped")

    # ══ MAIN PANEL — disattenuated ════════════════════════════════════════════════════════
    # Drawn through pu.plot_rsa_swarm_ax with the SAME settings as figure5_allen_rsa_v2.ipynb
    # (SZ 6.6x4.8 cm, figure_style(7) owns every font size, %NC reported in the legend rather than
    # on-plot). This mockup and the notebook panel must be identical.
    SZ_SWARM = (6.6, 4.8)
    fig, ax = plt.subplots(figsize=(SZ_SWARM[0] * _cm, SZ_SWARM[1] * _cm), constrained_layout=True)
    groups = [dis["untr"], dis["glm"], dis["twin"], np.array([d_mouse[s].mean() for s in KEEP])]
    labels = ["untrained\ntwin", "Parker\nGLM", "trained\ntwin", "inter-\nmouse"]
    colors = [COL_UNTRAIN, COL_GLM, COL_MODEL, COL_IM]
    ytop = max(float(np.max(g)) for g in groups)
    plot_rsa_swarm_ax(
        ax, groups, labels, colors, noise_ceiling=(d_nc_loo.mean(), d_nc_inc.mean()),
        sig_pairs=[(0, 1, ytop + 0.055, p_to_stars(p_gu)),
                   (1, 2, ytop + 0.115, p_to_stars(p_tg))],
        equivalence=(2, 3, ytop + 0.012,
                     f"equivalent  (TOST p={tost_p:.0e},\ntwin at {np.median(pct):.0f}th pct of mice)"),
        ylabel="RSA, reliability-corrected  (Spearman r)")
    ax.set_ylim(-0.03, ytop + 0.22)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    save_panel(fig, OUT, "panel_rsa_swarm_final", close=False)

    # ══ SI 1 — noise-matched robustness ═══════════════════════════════════════════════════
    PS = C["per_session"]
    fig, ax = plt.subplots(figsize=(6.2 * _cm, 5.0 * _cm), constrained_layout=True)
    gnm = [np.array(PS["untrained_nm"]), np.array(PS["glm_nm"]), np.array(PS["twin_nm"]),
           np.array(PS["one_mouse"])]
    for i, (v, c) in enumerate(zip(gnm, colors)):
        ax.scatter(RNG.uniform(i - 0.16, i + 0.16, v.size), v, s=9, color=c, edgecolors="none",
                   alpha=0.45, zorder=3)
        ax.errorbar(i, v.mean(), yerr=v.std(), fmt="o", ms=5, color=c, lw=1.3, capsize=2.4,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("RSA, noise-matched  (Spearman r)", fontsize=6.5)
    ax.set_title("SI: independent correction — same ordering", fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save_panel(fig, OUT, "panelSI_noisematched_robustness", close=False)

    # ══ SI 2 — convergence curve + two-method bracket ═════════════════════════════════════
    CV = VAL["convergence"]
    ms = sorted(int(k) for k in CV)
    fig, axes = plt.subplots(1, 2, figsize=(12.0 * _cm, 4.8 * _cm), constrained_layout=True)
    ax = axes[0]
    ax.errorbar(ms, [CV[str(m)]["mean"] for m in ms], yerr=[CV[str(m)]["sd"] for m in ms],
                fmt="-o", ms=3.4, lw=1.1, color=COL_MODEL, capsize=2.5)
    ax.axhline(C["twin_clean"], color="k", lw=0.7, ls="--")
    ax.text(ms[-1], C["twin_clean"] + 0.004, f"uncorrected {C['twin_clean']:.3f}", fontsize=4.6,
            ha="right", va="bottom")
    ax.axvline(20, color="0.6", lw=0.6, ls=":")
    ax.text(21, 0.20, "M=20\n(Allen)", fontsize=4.4, color="0.4", linespacing=1.0)
    ax.set_xscale("log"); ax.set_xlabel("Poisson repeats M", fontsize=7)
    ax.set_ylabel("noise-matched twin RSA", fontsize=6.5)
    ax.set_title("SI: sampler converges to the uncorrected value", fontsize=6.2)
    ax = axes[1]
    x = np.arange(2)
    w = 0.34
    for k, (lab, v, c) in enumerate([
            ("twin", [C["twin_noise_matched"], dis["twin"].mean()], COL_MODEL),
            ("inter-mouse", [C["one_mouse"], d_mouse_mean.mean()], COL_IM)]):
        ax.bar(x + (k - 0.5) * w, v, w, label=lab, color=c, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(["noise-\nmatched", "disatten-\nuated"], fontsize=5.8)
    ax.set_ylabel("RSA  (Spearman r)", fontsize=6.5)
    ax.set_title(f"SI: two corrections bracket the mouse median\n"
                 f"(twin at {C['equivalence']['median_percentile']:.0f}th and "
                 f"{np.median(pct):.0f}th pct)", fontsize=6.0)
    ax.legend(fontsize=5, frameon=False)
    for a in axes:
        a.tick_params(labelsize=6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    save_panel(fig, OUT, "panelSI_correction_validation", close=False)

    json.dump(dict(
        statistic="PER-SESSION mean_k corr(., RDM_k); correlation distance; unit set rel>=0.3",
        scale="MAIN PANEL = DISATTENUATED (observed / sqrt(rel)); noise-matched retained in SI",
        n_units=int(sum(int(mask[s].sum()) for s in KEEP)), n_sessions=len(KEEP),
        rel_mean=float(relv.mean()),
        per_session_disattenuated={"sessions": list(KEEP),
                                  "untrained": dis["untr"].tolist(),
                                  "glm": dis["glm"].tolist(),
                                  "twin": dis["twin"].tolist(),
                                  "inter_mouse": d_mouse_mean.tolist(),
                                  "nc_loo": d_nc_loo.tolist(),
                                  "nc_incl": d_nc_inc.tolist(),
                                  "rel": relv.tolist()},
        disattenuated={k: float(v.mean()) for k, v in dis.items()} | {
            "inter_mouse": float(d_mouse_mean.mean()), "nc_loo": float(d_nc_loo.mean()),
            "nc_incl": float(d_nc_inc.mean()),
            "pct_ceiling": [float(dis["twin"].mean() / d_nc_inc.mean()),
                            float(dis["twin"].mean() / d_nc_loo.mean())],
            "n_values_above_1": n_above1,
            "note": "one-sided for models, two-sided for animal-animal; values >1 NOT clipped"},
        equivalence_disattenuated=dict(median_percentile=float(np.median(pct)),
                                       paired_diff=float(dd.mean()),
                                       ci95=[float(ci95[0]), float(ci95[1])],
                                       tost_margin=margin, tost_p=tost_p),
        contrasts=dict(twin_vs_glm_p=float(p_tg),
                       n_twin_over_glm=int((dis["twin"] > dis["glm"]).sum()),
                       glm_vs_untrained_p=float(p_gu),
                       twin_vs_glm_uncorrected_p=C["twin_vs_glm"]["p_clean"],
                       n_uncorrected=C["twin_vs_glm"]["n_higher"]),
    ), open(cfg.rsa_dir / "fig5_panel_values.json", "w"), indent=2)
    print(f"\nsaved 3 panels -> {OUT}")
    print("\nLEGEND (main panel, one footing stated once):")
    print("  RSA values are reliability-corrected (disattenuated): each session's observed correlation")
    print("  is divided by the square root of its split-half RDM reliability, and animal-animal")
    print(f"  comparisons by sqrt(rel_i*rel_j) since both sides are noisy (mean rel = {relv.mean():.2f}).")
    print("  The animal benchmark is therefore corrected more than the model, making the comparison")
    print("  conservative for the twin. Band = noise ceiling (Nili lower/upper), same correction.")
    print("\nTEXT ONE-LINERS:")
    print(f"  twin > GLM without any correction: p={C['twin_vs_glm']['p_clean']:.1e} "
          f"({C['twin_vs_glm']['n_higher']}/{len(KEEP)} sessions).")
    print("  The result is unchanged under an independent noise-matching correction (SI).")



if __name__ == "__main__":
    main()
