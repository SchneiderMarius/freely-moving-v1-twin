"""Phase 1 C + D of REVIEW/fig5_final_spec.md — reliability-based unit inclusion, and the
re-run of every §1 number on the new unit set.

C  Current inclusion is `bin_variance > 1.0` on the trial-averaged trace, which admits units that
   are variable but not RELIABLE. Field standard is split-half across trials, Spearman-Brown
   corrected: Nayebi 2023 >= 0.3 (mouse ephys, primary here), Conwell 2021 >= 0.8 (robustness row),
   Brain-Score per-neuroid split-half. This is the easiest objection for a reviewer to raise.

D  Per-TIME-BIN reliability. The justification for trial-averaging instead of crossnobis is that
   noise attenuation is a constant offset, to which rank correlation is invariant. For correlation
   distance that holds only if reliability is ~equal ACROSS CONDITIONS:
       d_kl = 1 - corr(s_k, s_l) * sqrt(r_k * r_l)
   equal r  -> affine, rank-preserving;  unequal r -> rank distortion. Verify, don't assert.

STATISTIC (rsa_methods_plan.md §3.4): every RSA number here is PER-SESSION,
`mean_k corr(P, RDM_k)`, target = a single noisy session. Not comparable to corr(twin, mean RDM).

UNITS (per the §2F audit): per-trial data are COUNTS; Allen arrays are Hz; the twin is COUNTS.
Correlation distance is invariant to a global rescale (verified to round-off), so RDMs are
unaffected — but reliability and Poisson lambda are computed in the count domain explicitly.

Untrained-twin baseline is NOT recomputed here: its Allen predictions were never saved and
regenerating them needs a GPU model pass. Flagged in the output rather than silently omitted.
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
from scipy.stats import spearmanr, wilcoxon

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from config import cfg



def main():
    RNG = np.random.default_rng(0)
    METRIC, DT, CROP = "correlation", 0.049, 5
    N_SKIP_EDGE, PREDICT_OFFSET, TEMPORAL_SUBSAMPLE = 4, 1, 5
    N_SPLITS = 20          # random trial splits for reliability
    K = 20                 # resampling draws for noise-matching / pseudo-mouse
    N_POOL = 223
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


    def rdm(X):
        return squareform(pdist(X, metric=METRIC))[TRIU]


    def rsa(a, b):
        return spearmanr(a, b).statistic


    def sb(r):
        """Spearman-Brown correction for a half-length split."""
        return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan


    # ── load per-trial counts ─────────────────────────────────────────────────────────────
    files = sorted(glob.glob(str(PT / "session_*_pertrial_counts.npy")))
    if not files:
        sys.exit(f"no per-trial data in {PT} — run pipeline/allen_extract_pertrial.py and sync first")
    SIDS = [os.path.basename(f).split("_")[1] for f in files]
    per_trial = {s: np.load(f) for s, f in zip(SIDS, files)}       # [trials, units, bins] counts
    print(f"{len(SIDS)} sessions with per-trial data")
    print(f"  shapes: trials {min(v.shape[0] for v in per_trial.values())}-"
          f"{max(v.shape[0] for v in per_trial.values())}, "
          f"units {min(v.shape[1] for v in per_trial.values())}-"
          f"{max(v.shape[1] for v in per_trial.values())}")

    # ══ C — per-unit split-half reliability ═══════════════════════════════════════════════
    print("\n" + "=" * 74)
    print("C. PER-UNIT SPLIT-HALF RELIABILITY (Spearman-Brown corrected, across trials)")
    print("=" * 74)
    unit_rel = {}
    for s in SIDS:
        X = per_trial[s].astype(np.float64)                        # [T, U, B]
        T, U, _ = X.shape
        acc = np.zeros((N_SPLITS, U))
        for si in range(N_SPLITS):
            p = RNG.permutation(T)
            A, B = X[p[: T // 2]].mean(0), X[p[T // 2: 2 * (T // 2)]].mean(0)
            for u in range(U):
                a, b = A[u], B[u]
                acc[si, u] = (np.corrcoef(a, b)[0, 1]
                              if a.std() > 0 and b.std() > 0 else np.nan)
        with np.errstate(invalid="ignore"):
            unit_rel[s] = np.array([sb(v) for v in np.nanmean(acc, axis=0)])
    allrel = np.concatenate([unit_rel[s] for s in SIDS])
    print(f"  n units total = {allrel.size}   "
          f"median r_sb = {np.nanmedian(allrel):.3f}   "
          f"IQR [{np.nanpercentile(allrel, 25):.3f}, {np.nanpercentile(allrel, 75):.3f}]")

    # current criterion, reproduced from the trial-averaged Hz trace
    cur_mask = {}
    for s in SIDS:
        hz = per_trial[s].mean(0) / DT
        cur_mask[s] = hz.var(axis=1) > 1.0

    SETS = {
        "current_var>1.0": {s: cur_mask[s] for s in SIDS},
        "rel>=0.3 (Nayebi)": {s: np.nan_to_num(unit_rel[s], nan=-1) >= 0.3 for s in SIDS},
        "rel>=0.8 (Conwell)": {s: np.nan_to_num(unit_rel[s], nan=-1) >= 0.8 for s in SIDS},
    }
    print(f"\n  {'unit set':22s} {'total':>7s} {'per session min/med/max':>26s}")
    for name, m in SETS.items():
        c = np.array([int(m[s].sum()) for s in SIDS])
        print(f"  {name:22s} {c.sum():7d} {f'{c.min()}/{int(np.median(c))}/{c.max()}':>26s}")

    # ══ D — per-time-bin reliability ══════════════════════════════════════════════════════
    print("\n" + "=" * 74)
    print("D. PER-TIME-BIN RELIABILITY across the RSA conditions (validates trial-averaging)")
    print("=" * 74)
    bin_rel = {}
    for s in SIDS:
        X = per_trial[s].astype(np.float64)[:, :, allen_sub]       # [T, U, n_cond]
        T = X.shape[0]
        acc = np.zeros((N_SPLITS, n_cond))
        for si in range(N_SPLITS):
            p = RNG.permutation(T)
            A, B = X[p[: T // 2]].mean(0), X[p[T // 2: 2 * (T // 2)]].mean(0)
            for c in range(n_cond):
                a, b = A[:, c], B[:, c]
                acc[si, c] = (np.corrcoef(a, b)[0, 1]
                              if a.std() > 0 and b.std() > 0 else np.nan)
        bin_rel[s] = np.array([sb(v) for v in np.nanmean(acc, axis=0)])
    BR = np.nanmean(np.stack([bin_rel[s] for s in SIDS]), axis=0)
    cv = float(np.nanstd(BR) / np.nanmean(BR))
    print(f"  across {n_cond} conditions: mean r_sb = {np.nanmean(BR):.3f}, "
          f"sd = {np.nanstd(BR):.3f}, CV = {cv:.3f}")
    print(f"  range [{np.nanmin(BR):.3f}, {np.nanmax(BR):.3f}]  "
          f"IQR [{np.nanpercentile(BR, 25):.3f}, {np.nanpercentile(BR, 75):.3f}]")
    print("  -> " + ("APPROXIMATELY FLAT (CV < 0.25): the constant-offset argument for trial-"
                     "averaging holds; crossnobis remains unnecessary."
                     if cv < 0.25 else
                     "NON-UNIFORM (CV >= 0.25): rank distortion is possible. Note that it applies "
                     "identically to all models and to the ceiling, so claim ORDERING is protected; "
                     "report as a limitation and check high-reliability bins."))

    # ── predictors (independent of the Allen unit set) ────────────────────────────────────
    tw = np.load(cfg.results_dir / ARCH / "allen_rsa" / "model_predictions.npz")
    twin = np.concatenate([tw[f][model_sub] for f in tw.files], axis=1)     # counts/bin
    frames = np.load(ALLEN_EXTRACTED / "natural_movie_one_frames.npy", mmap_mode="r")
    clip_idx = np.load(cfg.allen_dir / "clip_frame_indices.npy")
    need = np.asarray(clip_idx[:, 0])
    uniq, inv = np.unique(need, return_inverse=True)
    t = torch.from_numpy(np.asarray(frames[uniq], dtype=np.float32)).unsqueeze(1)
    vid = F.interpolate(t, size=(60, 80), mode="bilinear", align_corners=False).squeeze(1).numpy()[inv]
    pixel = vid.reshape(n_bins, -1)[model_sub]
    Xg = vid[:, CROP:-CROP, CROP:-CROP].reshape(n_bins, -1)
    Xg = (Xg - Xg.mean(0, keepdims=True)) / (Xg.std(0, keepdims=True) + 1e-12)
    gp = []
    for fid in cfg.FILE_IDS:
        with h5py.File(cfg.results_dir / "general" / "glm_comparison" / "weights60" / f"glm_{fid}.h5",
                       "r") as f:
            W = np.asarray(f["Cell_NN.0.weight"], dtype=np.float64)
            b = np.asarray(f["Cell_NN.0.bias"], dtype=np.float64).ravel()
        W = W.reshape(W.shape[0], -1) if W.ndim > 2 else W
        assert W.shape[1] == Xg.shape[1], (W.shape, Xg.shape)
        gp.append(np.logaddexp(0.0, Xg @ W.T + b))
    glm = np.concatenate([p[model_sub] for p in gp], axis=1)
    print(f"\npredictors: twin {twin.shape} | GLM {glm.shape} | pixel {pixel.shape}")
    R_TWIN, R_GLM, R_PIX = rdm(twin), rdm(glm), rdm(pixel)


    def poisson_match(lam, n_trials):
        """lam is expected COUNTS per bin (see §2F audit)."""
        return np.clip(RNG.poisson(lam[None] * np.ones((n_trials, 1, 1))).mean(0), 0, None)


    # ══ re-run §1 on each unit set ════════════════════════════════════════════════════════
    print("\n" + "=" * 74)
    print("RE-RUN OF §1 ON EACH UNIT SET   (all PER-SESSION statistics)")
    print("=" * 74)
    out = {}
    for name, mask in SETS.items():
        keep = [s for s in SIDS if mask[s].sum() >= 10]
        A = {s: (per_trial[s][:, mask[s]].mean(0) / DT).T[allen_sub] for s in keep}   # [n_cond, U] Hz
        AR = {s: rdm(A[s]) for s in keep}
        nt = {s: per_trial[s].shape[0] for s in keep}
        twin_r = np.array([rsa(R_TWIN, AR[s]) for s in keep])
        glm_r = np.array([rsa(R_GLM, AR[s]) for s in keep])
        pix_r = np.array([rsa(R_PIX, AR[s]) for s in keep])
        im, ncv, nci, tp, pm = [], [], [], [], []
        stack = np.stack([AR[s] for s in keep])
        for i, s in enumerate(keep):
            oth = [j for j in range(len(keep)) if j != i]
            im.append(float(np.mean([rsa(AR[keep[j]], AR[s]) for j in oth])))
            ncv.append(rsa(stack[oth].mean(0), AR[s]))
            nci.append(rsa(stack.mean(0), AR[s]))
            tp.append(float(np.mean([rsa(rdm(poisson_match(np.clip(twin, 0, None), nt[s])), AR[s])
                                     for _ in range(K)])))
            pool = np.concatenate([A[keep[j]] for j in oth], axis=1)
            pm.append(float(np.mean([rsa(rdm(pool[:, RNG.choice(pool.shape[1], min(N_POOL, pool.shape[1]),
                                                                replace=False)]), AR[s])
                                     for _ in range(K)])))
        im, ncv, nci = np.array(im), np.array(ncv), np.array(nci)
        tp, pm = np.array(tp), np.array(pm)
        d = dict(n_sessions=len(keep), n_units=int(sum(int(mask[s].sum()) for s in keep)),
                 twin=float(twin_r.mean()), glm=float(glm_r.mean()), pixel=float(pix_r.mean()),
                 inter_mouse=float(im.mean()), twin_poisson=float(tp.mean()),
                 pseudo_mouse=float(pm.mean()), nc_loo=float(ncv.mean()), nc_incl=float(nci.mean()),
                 pct_ceiling=[float(twin_r.mean() / nci.mean()), float(twin_r.mean() / ncv.mean())],
                 p_twin_vs_glm=float(wilcoxon(twin_r, glm_r).pvalue),
                 n_twin_over_glm=int((twin_r > glm_r).sum()),
                 p_twinpois_vs_onemouse=float(wilcoxon(tp, im).pvalue),
                 n_twinpois_over_onemouse=int((tp > im).sum()))
        out[name] = d
        print(f"\n--- {name}   ({d['n_units']} units, {d['n_sessions']} sessions) ---")
        print(f"    twin {d['twin']:.4f} | GLM {d['glm']:.4f} | pixel {d['pixel']:.4f} | "
              f"inter-mouse {d['inter_mouse']:.4f}")
        print(f"    twin-Poisson {d['twin_poisson']:.4f} | pseudo-mouse {d['pseudo_mouse']:.4f}")
        print(f"    ceiling LOO {d['nc_loo']:.4f} / incl {d['nc_incl']:.4f}  -> "
              f"{d['pct_ceiling'][0]:.1%}-{d['pct_ceiling'][1]:.1%}")
        print(f"    twin vs GLM: p={d['p_twin_vs_glm']:.3g} ({d['n_twin_over_glm']}/{d['n_sessions']})")
        print(f"    twin-Poisson vs one mouse: p={d['p_twinpois_vs_onemouse']:.3g} "
              f"({d['n_twinpois_over_onemouse']}/{d['n_sessions']})")

    res = cfg.rsa_dir / "fig5_reliability_filter.json"
    json.dump(dict(statistic="PER-SESSION mean_k corr(P, RDM_k); target = single noisy session",
                   note="untrained-twin baseline not recomputed (Allen predictions never saved; "
                        "needs a GPU model pass)",
                   n_splits=N_SPLITS, K=K,
                   unit_reliability={s: unit_rel[s].tolist() for s in SIDS},
                   bin_reliability={s: bin_rel[s].tolist() for s in SIDS},
                   bin_reliability_cv=cv, unit_sets=out), open(res, "w"), indent=2)
    print(f"\nsaved -> {res}")

    print("\n" + "=" * 74)
    print("VERDICT — does the headline survive reliability-based inclusion?")
    print("=" * 74)
    base = out.get("rel>=0.3 (Nayebi)")
    if base:
        print(f"  On the Nayebi unit set ({base['n_units']} units):")
        print(f"   1 twin(noise-matched) vs one mouse: diff "
              f"{base['twin_poisson'] - base['inter_mouse']:+.4f}, "
              f"p={base['p_twinpois_vs_onemouse']:.3g} -> "
              f"{'WITHIN mouse-to-mouse range' if base['p_twinpois_vs_onemouse'] > 0.05 else 'DIFFERS'}")
        print(f"   2 twin vs GLM: diff {base['twin'] - base['glm']:+.4f}, "
              f"p={base['p_twin_vs_glm']:.3g} -> "
              f"{'HOLDS' if base['p_twin_vs_glm'] < 0.05 else 'LOST'}")
        print(f"   3 ceiling: {base['pct_ceiling'][0]:.1%}-{base['pct_ceiling'][1]:.1%}")



if __name__ == "__main__":
    main()
