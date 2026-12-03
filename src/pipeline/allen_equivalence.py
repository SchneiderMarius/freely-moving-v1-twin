"""Phase 2 (A, B) + Phase 3 (E) of REVIEW/fig5_final_spec.md.

Runs on the Phase-1 reliability-filtered unit set produced by pipeline/allen_reliability_filter.py.

A  EQUIVALENCE TEST for the headline. p=0.67 is a non-significant DIFFERENCE, not evidence of
   equivalence — the most common way this claim dies in review. Two complementary forms:
     (i)  percentile of the noise-matched twin within the individual-mouse distribution {M_ji}
          for each held-out session i (self-calibrating; no arbitrary margin)
     (ii) TOST on the paired per-session difference, with the equivalence margin set to the SD of
          the mouse-to-mouse difference distribution — biology defines the margin, not us
   Plus the 95% CI on the difference either way.

B  NOISE-MATCH ALL DETERMINISTIC MODELS so any shared model/mouse axis is comparable.
   Applied to the twin and the GLM (both emit firing rates -> Poisson is meaningful).
   NOT applied to the pixel model: pixel intensities are not spike counts, so Poisson-sampling
   them has no interpretation. Flagged rather than faked. The untrained twin is unavailable
   (its Allen predictions were never saved; regenerating needs a GPU pass).

E  SECOND DISTANCE MEASURE (Phase 3). Soni 2024 report mean across-measure rank correlation of
   only 0.13 in V1, so single-measure results are fragile there. Repeat the headline comparisons
   under MEAN-REMOVED SQUARED EUCLIDEAN (Bossio Botero & Kriegeskorte's recommendation; removing
   the condition mean addresses the same global population-rate drift that motivated correlation
   distance). Per the spec, CKA/CCA are deliberately NOT used (Kornblith 2019 Thm 1: any
   invertible-linear-invariant statistic is degenerate once units >= conditions, which is this
   regime).

STATISTIC: every RSA value is PER-SESSION, mean_k corr(P, RDM_k), target = a single noisy session.
UNITS: per-trial data and the twin are COUNTS; Poisson lambda is counts per bin.
"""
import os
import sys
import glob
import json

import numpy as np
import h5py
import torch
import torch.nn.functional as F
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, wilcoxon, ttest_rel

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from config import cfg



def main():
    RNG = np.random.default_rng(0)
    DT, CROP = 0.049, 5
    N_SKIP_EDGE, PREDICT_OFFSET, TEMPORAL_SUBSAMPLE = 4, 1, 5
    K = 30
    REL_THRESH = 0.3                     # Nayebi primary (see spec §2C)
    # allen_extracted_data/ is repo-relative, written by allen_extract_frames.py;
    # clip_frame_indices.npy comes from allen_extract.py via cfg.allen_dir.
    ALLEN_EXTRACTED = Path(_root) / "allen_extracted_data"
    PT = cfg.results_dir / "general" / "allen_data" / "pertrial"
    ARCH = cfg.ARCHITECTURE_NAME

    meta = json.load(open(cfg.allen_dir / "metadata.json"))
    n_bins = meta["n_time_bins"]
    model_bins = np.arange(N_SKIP_EDGE, n_bins - PREDICT_OFFSET)
    allen_bins = model_bins + PREDICT_OFFSET
    sub = np.arange(0, len(model_bins), TEMPORAL_SUBSAMPLE)
    model_sub, allen_sub = model_bins[sub], allen_bins[sub]
    n_cond = len(sub)
    TRIU = np.triu_indices(n_cond, k=1)

    relf = cfg.rsa_dir / "fig5_reliability_filter.json"
    if not relf.exists():
        sys.exit(f"missing {relf} — run pipeline/allen_reliability_filter.py first (Phase 1)")
    REL = json.load(open(relf))
    unit_rel = {s: np.asarray(v, float) for s, v in REL["unit_reliability"].items()}


    # ── distance measures ─────────────────────────────────────────────────────────────────
    def rdm_corr(X):
        return squareform(pdist(X, metric="correlation"))[TRIU]


    def rdm_sqeuc_mr(X):
        """Mean-removed squared Euclidean: subtract each condition's mean across neurons first."""
        Z = X - X.mean(axis=1, keepdims=True)
        return squareform(pdist(Z, metric="sqeuclidean"))[TRIU]


    MEASURES = {"correlation": rdm_corr, "sqeuclidean_meanremoved": rdm_sqeuc_mr}


    def rsa(a, b):
        return spearmanr(a, b).statistic


    def poisson_match(lam, n_trials):
        return np.clip(RNG.poisson(lam[None] * np.ones((n_trials, 1, 1))).mean(0), 0, None)


    # ── data ──────────────────────────────────────────────────────────────────────────────
    files = sorted(glob.glob(str(PT / "session_*_pertrial_counts.npy")))
    SIDS = [os.path.basename(f).split("_")[1] for f in files]
    per_trial = {s: np.load(f) for s, f in zip(SIDS, files)}
    mask = {s: np.nan_to_num(unit_rel[s], nan=-1) >= REL_THRESH for s in SIDS}
    KEEP = [s for s in SIDS if mask[s].sum() >= 10]
    A_hz = {s: (per_trial[s][:, mask[s]].mean(0) / DT).T[allen_sub] for s in KEEP}
    NT = {s: per_trial[s].shape[0] for s in KEEP}
    print(f"Phase-1 unit set (rel >= {REL_THRESH}): {sum(int(mask[s].sum()) for s in KEEP)} units, "
          f"{len(KEEP)} sessions")

    tw = np.load(cfg.results_dir / ARCH / "allen_rsa" / "model_predictions.npz")
    twin = np.clip(np.concatenate([tw[f][model_sub] for f in tw.files], axis=1), 0, None)
    frames = np.load(ALLEN_EXTRACTED / "natural_movie_one_frames.npy", mmap_mode="r")
    clip_idx = np.load(cfg.allen_dir / "clip_frame_indices.npy")
    uniq, inv = np.unique(np.asarray(clip_idx[:, 0]), return_inverse=True)
    t = torch.from_numpy(np.asarray(frames[uniq], dtype=np.float32)).unsqueeze(1)
    vid = F.interpolate(t, size=(60, 80), mode="bilinear", align_corners=False).squeeze(1).numpy()[inv]
    pixel = vid.reshape(n_bins, -1)[model_sub]
    Xg = vid[:, CROP:-CROP, CROP:-CROP].reshape(n_bins, -1)
    Xg = (Xg - Xg.mean(0, keepdims=True)) / (Xg.std(0, keepdims=True) + 1e-12)
    gp = []
    for fid in cfg.FILE_IDS:
        with h5py.File(cfg.results_dir / "general" / "glm_comparison" / "weights60" / f"glm_{fid}.h5",
                       "r") as f:
            W = np.asarray(f["Cell_NN.0.weight"], np.float64)
            b = np.asarray(f["Cell_NN.0.bias"], np.float64).ravel()
        W = W.reshape(W.shape[0], -1) if W.ndim > 2 else W
        gp.append(np.logaddexp(0.0, Xg @ W.T + b))
    glm = np.clip(np.concatenate([p[model_sub] for p in gp], axis=1), 0, None)


    def assert_counts_per_bin(X, name):
        """Guard against the counts-vs-Hz trap (it has now caused three bugs in this project).

        A spike COUNT per ~50 ms bin is O(0.1-5) for cortical rates of a few to a few tens of Hz.
        A value in Hz would be O(1-100) with a mean well above 5. Anything outside the count range
        means a rate was about to be used where lambda is required.
        """
        m = float(np.mean(X))
        assert 0.01 < m < 5.0, (f"{name}: mean {m:.3f} is outside the plausible counts-per-bin range "
                                f"(0.01-5). If this is Hz, multiply by DT before Poisson sampling.")
        print(f"  units OK: {name} mean {m:.3f} counts/bin = {m / DT:.1f} Hz")


    # BOTH the twin and the GLM emit spike COUNTS per bin, so each IS its own Poisson lambda.
    # The GLM was fit on Parker's `model_nsp` = counts per 50 ms bin; an earlier version of this
    # script multiplied it by DT again, driving lambda ~20x too low and collapsing the noise-matched
    # GLM to 0.0158. Same trap as fr_mean and 05e_allen_noise_matched.

    # Untrained (random-init) twin — recovered from the ref tree rather than regenerated; verified to
    # reproduce the published 0.1827 exactly on the original unit set. Also counts per bin.
    tu = np.load(cfg.results_dir / ARCH / "allen_rsa" / "model_predictions_untrained.npz")
    untr = np.clip(np.concatenate([tu[f][model_sub] for f in tu.files], axis=1), 0, None)
    print(f"twin {twin.shape} | GLM {glm.shape} | untrained {untr.shape} | pixel {pixel.shape}")
    assert_counts_per_bin(twin, "twin")
    assert_counts_per_bin(glm, "GLM")
    assert_counts_per_bin(untr, "untrained")

    OUT = {"statistic": "PER-SESSION mean_k corr(P, RDM_k); target = single noisy session",
           "unit_set": f"split-half reliability (Spearman-Brown) >= {REL_THRESH}",
           "n_units": int(sum(int(mask[s].sum()) for s in KEEP)), "n_sessions": len(KEEP),
           "excluded": {"pixel_noise_match": "pixel intensities are not spike counts; "
                                             "Poisson matching has no interpretation"}}

    for mname, RDM in MEASURES.items():
        print("\n" + "=" * 74)
        print(f"MEASURE: {mname}" + ("   [Phase 3 E robustness]" if mname != "correlation" else ""))
        print("=" * 74)
        AR = {s: RDM(A_hz[s]) for s in KEEP}
        R_tw, R_glm, R_pix, R_un = RDM(twin), RDM(glm), RDM(pixel), RDM(untr)

        twin_clean = np.array([rsa(R_tw, AR[s]) for s in KEEP])
        glm_clean = np.array([rsa(R_glm, AR[s]) for s in KEEP])
        pix_clean = np.array([rsa(R_pix, AR[s]) for s in KEEP])
        unt_clean = np.array([rsa(R_un, AR[s]) for s in KEEP])

        # ── B: noise-match the deterministic rate models ─────────────────────────────────
        twin_nm, glm_nm, unt_nm, other_mean, pct, ncv, nci = [], [], [], [], [], [], []
        Mji = {}
        stack = np.stack([AR[s] for s in KEEP])
        for i, s in enumerate(KEEP):
            oth = [j for j in range(len(KEEP)) if j != i]
            twin_nm.append(np.mean([rsa(RDM(poisson_match(twin, NT[s])), AR[s]) for _ in range(K)]))
            glm_nm.append(np.mean([rsa(RDM(poisson_match(glm, NT[s])), AR[s])
                                   for _ in range(K)]))
            unt_nm.append(np.mean([rsa(RDM(poisson_match(untr, NT[s])), AR[s])
                                   for _ in range(K)]))
            m = np.array([rsa(AR[KEEP[j]], AR[s]) for j in oth])       # the 25 individual mice
            Mji[s] = m
            other_mean.append(m.mean())
            pct.append(float((m < twin_nm[-1]).mean() * 100))
            ncv.append(rsa(stack[oth].mean(0), AR[s]))
            nci.append(rsa(stack.mean(0), AR[s]))
        twin_nm, glm_nm, unt_nm = np.array(twin_nm), np.array(glm_nm), np.array(unt_nm)
        other_mean, pct = np.array(other_mean), np.array(pct)
        ncv, nci = np.array(ncv), np.array(nci)

        print(f"  {'quantity':26s} {'clean':>9s} {'noise-matched':>14s}")
        print(f"  {'twin':26s} {twin_clean.mean():9.4f} {twin_nm.mean():14.4f}")
        print(f"  {'Parker GLM':26s} {glm_clean.mean():9.4f} {glm_nm.mean():14.4f}")
        print(f"  {'pixel':26s} {pix_clean.mean():9.4f} {'n/a':>14s}")
        print(f"  {'untrained twin':26s} {unt_clean.mean():9.4f} {unt_nm.mean():14.4f}")
        print(f"  {'one mouse (individual)':26s} {other_mean.mean():9.4f}")
        print(f"  {'noise ceiling LOO/incl':26s} {ncv.mean():9.4f} {nci.mean():14.4f}")
        print(f"  -> twin / ceiling = {twin_clean.mean() / nci.mean():.1%} - "
              f"{twin_clean.mean() / ncv.mean():.1%}")

        p_tg = wilcoxon(twin_clean, glm_clean).pvalue
        p_tg_nm = wilcoxon(twin_nm, glm_nm).pvalue
        print(f"\n  twin vs GLM: clean p={p_tg:.3g} ({int((twin_clean > glm_clean).sum())}/{len(KEEP)})"
              f" | noise-matched p={p_tg_nm:.3g} ({int((twin_nm > glm_nm).sum())}/{len(KEEP)})")

        # ── A: equivalence ───────────────────────────────────────────────────────────────
        d = twin_nm - other_mean
        n = len(d)
        ci = (d.mean() - 1.96 * d.std(ddof=1) / np.sqrt(n),
              d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(n))
        # margin = SD of the mouse-to-mouse difference distribution (biology sets the margin)
        mm = np.concatenate([Mji[s] - other_mean[i] for i, s in enumerate(KEEP)])
        margin = float(mm.std(ddof=1))
        t_lo = ttest_rel(twin_nm, other_mean + (-margin), alternative="greater").pvalue
        t_hi = ttest_rel(twin_nm, other_mean + margin, alternative="less").pvalue
        tost_p = max(t_lo, t_hi)
        print(f"\n  [A] EQUIVALENCE")
        print(f"      percentile of twin within the 25 individual mice: "
              f"median {np.median(pct):.1f}, IQR [{np.percentile(pct, 25):.1f}, "
              f"{np.percentile(pct, 75):.1f}], range [{pct.min():.0f}, {pct.max():.0f}]")
        print(f"      paired diff (twin_nm - mean other mice) = {d.mean():+.4f}  "
              f"95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
        print(f"      TOST margin = SD of mouse-to-mouse differences = {margin:.4f}")
        print(f"      TOST p = {tost_p:.4g} -> "
              f"{'EQUIVALENT within mouse-to-mouse variability' if tost_p < 0.05 else 'NOT established'}")
        print(f"      Wilcoxon (difference test) p = {wilcoxon(twin_nm, other_mean).pvalue:.3g}")

        OUT[mname] = dict(
            twin_clean=float(twin_clean.mean()), twin_noise_matched=float(twin_nm.mean()),
            glm_clean=float(glm_clean.mean()), glm_noise_matched=float(glm_nm.mean()),
            pixel_clean=float(pix_clean.mean()), one_mouse=float(other_mean.mean()),
            untrained_clean=float(unt_clean.mean()), untrained_noise_matched=float(unt_nm.mean()),
            twin_vs_untrained_p=float(wilcoxon(twin_nm, unt_nm).pvalue),
            n_twin_over_untrained=int((twin_nm > unt_nm).sum()),
            nc_loo=float(ncv.mean()), nc_incl=float(nci.mean()),
            pct_ceiling=[float(twin_clean.mean() / nci.mean()),
                         float(twin_clean.mean() / ncv.mean())],
            twin_vs_glm=dict(p_clean=float(p_tg), p_noise_matched=float(p_tg_nm),
                             n_higher=int((twin_clean > glm_clean).sum()), n=len(KEEP)),
            per_session=dict(sessions=list(KEEP),
                             twin_clean=twin_clean.tolist(), twin_nm=twin_nm.tolist(),
                             glm_clean=glm_clean.tolist(), glm_nm=glm_nm.tolist(),
                             untrained_clean=unt_clean.tolist(), untrained_nm=unt_nm.tolist(),
                             pixel_clean=pix_clean.tolist(), one_mouse=other_mean.tolist(),
                             nc_loo=ncv.tolist(), nc_incl=nci.tolist()),
            equivalence=dict(percentiles=pct.tolist(), median_percentile=float(np.median(pct)),
                             paired_diff=float(d.mean()), ci95=[float(ci[0]), float(ci[1])],
                             tost_margin=margin, tost_p=float(tost_p),
                             wilcoxon_p=float(wilcoxon(twin_nm, other_mean).pvalue)))

    # ══ §5 — corrected two-factor bootstrap (Schuett 2023) ═══════════════════════════════
    # Resample BOTH sessions and conditions, so the CI generalises over mice AND stimuli. We clear
    # both of Schuett's minimums (26 sessions >= 20; 122 conditions >= 40), which is rare in this
    # literature. Conditions are bootstrapped in BLOCKS of 16 (~3.9 s) because adjacent movie bins are
    # autocorrelated (r=0.881 at lag 1, 0.111 at lag 16) — resampling single bins would understate
    # the CI exactly as the free permutation understated the null.
    print("\n" + "=" * 74)
    print("§5 TWO-FACTOR BOOTSTRAP (sessions x condition-blocks, correlation distance)")
    print("=" * 74)
    BLOCK, NBOOT = 16, 2000
    AR = {s: rdm_corr(A_hz[s]) for s in KEEP}
    iu_r, iu_c = TRIU
    blocks = [np.arange(b, min(b + BLOCK, n_cond)) for b in range(0, n_cond, BLOCK)]
    Rtw_full, Rglm_full = rdm_corr(twin), rdm_corr(glm)
    bt_twin, bt_diff = np.empty(NBOOT), np.empty(NBOOT)
    for bi in range(NBOOT):
        sess = RNG.choice(len(KEEP), len(KEEP), replace=True)
        conds = np.concatenate([blocks[j] for j in RNG.choice(len(blocks), len(blocks), replace=True)])
        keepmask = np.isin(iu_r, conds) & np.isin(iu_c, conds)
        if keepmask.sum() < 100:
            bt_twin[bi] = bt_diff[bi] = np.nan
            continue
        tw_v = [rsa(Rtw_full[keepmask], AR[KEEP[i]][keepmask]) for i in sess]
        gl_v = [rsa(Rglm_full[keepmask], AR[KEEP[i]][keepmask]) for i in sess]
        bt_twin[bi] = np.mean(tw_v)
        bt_diff[bi] = np.mean(tw_v) - np.mean(gl_v)
    lo_t, hi_t = np.nanpercentile(bt_twin, [2.5, 97.5])
    lo_d, hi_d = np.nanpercentile(bt_diff, [2.5, 97.5])
    print(f"  twin RSA          : {np.nanmean(bt_twin):.4f}  95% CI [{lo_t:.4f}, {hi_t:.4f}]")
    print(f"  twin - GLM        : {np.nanmean(bt_diff):+.4f}  95% CI [{lo_d:+.4f}, {hi_d:+.4f}]  "
          f"-> {'excludes 0' if lo_d > 0 else 'INCLUDES 0'}")
    print(f"  generalises over mice AND stimuli (blocks of {BLOCK} bins ~ "
          f"{BLOCK * TEMPORAL_SUBSAMPLE * 0.049:.1f} s)")
    OUT["bootstrap_two_factor"] = dict(
        n_boot=NBOOT, block_len=BLOCK, twin_mean=float(np.nanmean(bt_twin)),
        twin_ci95=[float(lo_t), float(hi_t)], twin_minus_glm=float(np.nanmean(bt_diff)),
        twin_minus_glm_ci95=[float(lo_d), float(hi_d)], excludes_zero=bool(lo_d > 0))

    res = cfg.rsa_dir / "fig5_final.json"
    json.dump(OUT, open(res, "w"), indent=2)
    print(f"\nsaved -> {res}")

    print("\n" + "=" * 74)
    print("VERDICT (correlation distance, Phase-1 unit set)")
    print("=" * 74)
    c = OUT["correlation"]
    e = c["equivalence"]
    print(f"  1 HEADLINE  twin within mouse-to-mouse range: median percentile "
          f"{e['median_percentile']:.0f}, TOST p={e['tost_p']:.3g} -> "
          f"{'LICENSED' if e['tost_p'] < 0.05 else 'NOT licensed — report CI only'}")
    print(f"  2 SECOND    twin > GLM: p={c['twin_vs_glm']['p_clean']:.3g} -> "
          f"{'HOLDS' if c['twin_vs_glm']['p_clean'] < 0.05 else 'LOST'}")
    print(f"  3 DEMOTED   {c['pct_ceiling'][0]:.0%}-{c['pct_ceiling'][1]:.0%} of the noise ceiling")
    if "sqeuclidean_meanremoved" in OUT:
        s2 = OUT["sqeuclidean_meanremoved"]
        same = ((s2["twin_clean"] > s2["glm_clean"]) == (c["twin_clean"] > c["glm_clean"]))
        print(f"  E ROBUST    claim ordering under mean-removed sq-Euclidean: "
              f"{'PRESERVED' if same else 'CHANGED — investigate'}")



if __name__ == "__main__":
    main()
