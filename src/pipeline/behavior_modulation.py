"""
pipeline/behavior_modulation.py
============================
Comprehensive analysis of pure behavioral tuning from the dense behavior grid
(M4.4: sweep each behavioral variable over 11 z-steps, response averaged across
all visual conditions).

Covers all questions from behavioral_tuning_exploration_prompt.py:
  a) Fraction with significant modulation (Spearman permutation test + FDR)
  b) Modulation depth, signed direction (facilitation vs suppression)
  c) Behavior vs vision variance (CV ratio)
  d) Parker-style tuning curves per variable + example neurons
  e) Cell-type differences (BW vs NW): Mann-Whitney + bootstrap CI
  f) 6×6 behavioral correlation matrix (arousal vs specific channels)
  g) Per-mouse consistency (do effects replicate across all 3 mice?)
  h) Behavioral MD vs model prediction cc (are well-predicted neurons also tuned?)
  i) Summary SI figure decision table

Run: python pipeline/behavior_modulation.py
"""
import sys, os, pickle, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import spearmanr, mannwhitneyu, pearsonr

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root); sys.path.insert(0, os.path.join(_root, 'src'))
from config import cfg
from plot_utils import figure_style



def main():
    _cm = 1 / 2.54
    OUT = Path(_root) / "figures" / cfg.ARCHITECTURE_NAME / "behavior_grid"
    OUT.mkdir(parents=True, exist_ok=True)
    METRICS_DIR = cfg.grating_dir  # save metrics pkl alongside grid results

    N_PERM    = 1000   # permutations (sufficient for p~0.05 resolution)
    N_BOOT    = 500    # bootstrap resamples for CIs
    ALPHA_FDR = 0.05
    np.random.seed(42)

    # NOTE: this is a LOCAL palette for this script's own diagnostic figures only, and it does NOT
    # match src.plot_utils.BEHAV_COLORS (there speed is orange and pupil purple; here speed is red and
    # pupil blue). The paper panels never use these — figure3 imports the plot_utils palette — so the
    # divergence is harmless, but do not copy these values into a figure notebook.
    BEHAV_COLORS = {
        "speed":  "#C9492C", "pitch": "#D58C2E", "roll":  "#7C60C6",
        "eyerad": "#3D9CCC", "phi":   "#97BE49", "th":    "#29AF8C"
    }
    BEHAV_LABELS = {
        "speed":  "Running speed", "pitch": "Pitch (head elev.)",
        "roll":   "Roll (head tilt)", "phi":  "Yaw (head dir.)",
        "th":     "Eye azimuth (horiz.)", "eyerad": "Pupil radius"
    }

    # ── Load behavioral grid ──────────────────────────────────────────────────
    print("Loading behavioral grid...")
    with open(str(cfg.grating_dir / "behavior_grid_results.pkl"), "rb") as f:
        grid = pickle.load(f)

    results    = grid["results"]
    z_steps    = np.array(grid["z_steps"])
    bvars      = grid["behav_keys"]
    coarse_vis = grid.get("coarse_visual", {})
    n_z        = len(z_steps)
    z0_idx     = int(np.where(z_steps == 0.0)[0][0])
    # P10 and P90 z-step indices for signed MI
    p10_idx = int(np.argmin(np.abs(z_steps - (-1.5))))
    p90_idx = int(np.argmin(np.abs(z_steps - 1.5)))

    print(f"Variables: {bvars}  |  Z-steps ({n_z}): {z_steps}")

    # ── Build FR matrix per variable and per file_id ───────────────────────────
    fids_all = list(results[bvars[0]][float(z_steps[0])].keys())
    print(f"File IDs: {fids_all}")

    def build_fr_matrix_pooled(bvar):
        """[n_z, N_total] pooling across file_ids."""
        rows = []
        for z in z_steps:
            fid_data = results[bvar].get(float(z), results[bvar].get(z, {}))
            if fid_data:
                vals = np.concatenate([np.array(v, float) for v in fid_data.values()])
                rows.append(vals)
            else:
                rows.append(np.full(rows[0].shape if rows else (1,), np.nan))
        return np.array(rows)

    def build_fr_matrix_fid(bvar, fid):
        """[n_z, N_fid] for one file_id."""
        rows = []
        for z in z_steps:
            fid_data = results[bvar].get(float(z), results[bvar].get(z, {}))
            arr = fid_data.get(fid)
            if arr is not None:
                rows.append(np.array(arr, float))
            else:
                rows.append(np.full(rows[0].shape if rows else (1,), np.nan))
        return np.array(rows)

    FR       = {bv: build_fr_matrix_pooled(bv) for bv in bvars}
    FR_fid   = {bv: {fid: build_fr_matrix_fid(bv, fid) for fid in fids_all} for bv in bvars}
    N        = FR[bvars[0]].shape[1]
    N_per_fid = {fid: FR_fid[bvars[0]][fid].shape[1] for fid in fids_all}
    print(f"N neurons total: {N}   per mouse: {N_per_fid}")

    # ── Load cell-type labels ─────────────────────────────────────────────────
    try:
        with open(str(cfg.tuning_dir / "tuning_all_states.pkl"), "rb") as f:
            tuning = pickle.load(f)
        ei = np.array(tuning["cell_type"])
        bw_mask = (ei == 1); nw_mask = (ei != 1)
        n_bw = bw_mask.sum(); n_nw = nw_mask.sum()
        print(f"Cell types: {n_bw} BW, {n_nw} NW")
    except Exception as e:
        print(f"Cell types not loaded: {e}")
        bw_mask = np.zeros(N, bool); nw_mask = np.ones(N, bool)
        n_bw = 0; n_nw = N

    # ── Load prediction cc per neuron ─────────────────────────────────────────
    pred_cc = None
    try:
        with open(str(cfg.best_val_path()).replace("_val.pth", "_summary.pkl"), "rb") as f:
            summary = pickle.load(f)
        all_cc = []
        for fid in cfg.FILE_IDS:
            if fid in summary:
                cc = summary[fid].get("val_cc_smooth", summary[fid].get("val_cc", None))
                if cc is not None:
                    all_cc.append(np.array(cc))
        if all_cc:
            pred_cc = np.concatenate(all_cc)
            pred_cc = pred_cc[:N]  # trim to match behavior grid N
            print(f"Prediction cc: {len(pred_cc)} neurons, mean={pred_cc.mean():.3f}")
    except Exception as e:
        print(f"Prediction cc not loaded: {e}")

    # ── Load grating data for vision CV (per mouse) ───────────────────────────
    vis_cv_per_fid = {}
    try:
        with open(str(cfg.grating_dir / "grating_mean_speed_stationary.pkl"), "rb") as f:
            gdat = pickle.load(f)
        coarse_oris    = coarse_vis.get("oris", list(range(0, 360, 30)))
        coarse_sfs_vis = coarse_vis.get("sfs", [3, 8, 20])
        coarse_c_val   = coarse_vis.get("contrast", [0.714])[0]
        for fid, fid_data in gdat.items():
            vis_resps = [np.array(resp, float) for key, resp in fid_data.items()
                         if int(key[0]) in coarse_oris and int(key[1]) in coarse_sfs_vis
                         and abs(float(key[2]) - coarse_c_val) < 0.05]
            if vis_resps:
                vis_mat = np.array(vis_resps)
                vis_cv_per_fid[fid] = vis_mat.std(0) / (vis_mat.mean(0) + 1e-6)
                print(f"  {fid}: {len(vis_resps)} vis conds, vis_CV={vis_cv_per_fid[fid].mean():.3f}")
    except Exception as e:
        print(f"Grating data: {e}")

    # ══════════════════════════════════════════════════════════════════════════
    # Compute all metrics per neuron × behavioral variable
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*65}")
    print("Computing behavioral tuning metrics + significance tests...")
    print(f"{'='*65}")

    abs_z = np.abs(z_steps)

    MD       = np.zeros((len(bvars), N))   # modulation depth = (max-min)/(max+min)
    MI_signed= np.zeros((len(bvars), N))   # signed MI = (P90-P10)/|neutral|
    MG       = np.zeros((len(bvars), N))   # max gain above z=0
    MONO     = np.zeros((len(bvars), N))   # Spearman r (monotonicity, signed)
    PEAK     = np.zeros((len(bvars), N))   # |Spearman r| of |dev| vs |z| (peaked)
    STAT     = np.zeros((len(bvars), N))   # test stat = max(|MONO|, PEAK)
    P_PERM   = np.ones((len(bvars), N))    # permutation p-value

    for bi, bv in enumerate(bvars):
        mat = FR[bv]
        for ni in range(N):
            c = mat[:, ni]
            if np.any(np.isnan(c)):
                continue
            cmin, cmax = c.min(), c.max()
            MD[bi, ni]        = (cmax - cmin) / (cmax + cmin + 1e-8)
            bl                = c[z0_idx]
            MI_signed[bi, ni] = (c[p90_idx] - c[p10_idx]) / (abs(bl) + 1e-8)
            MG[bi, ni]        = (cmax - bl) / (abs(bl) + 1e-6)
            r_mono            = spearmanr(z_steps, c).statistic
            MONO[bi, ni]      = r_mono
            dev               = np.abs(c - bl)
            r_peak            = abs(spearmanr(abs_z, dev).statistic)
            PEAK[bi, ni]      = r_peak
            STAT[bi, ni]      = max(abs(r_mono), r_peak)

        # ── Vectorized permutation test ─────────────────────────────────────
        # Pre-generate all permuted z-label orders → [N_PERM, n_z]
        perm_idx = np.array([np.random.permutation(n_z) for _ in range(N_PERM)])
        z_perm   = z_steps[perm_idx]              # [N_PERM, n_z]
        absz_perm= np.abs(z_perm)                 # [N_PERM, n_z]
        obs_stat = STAT[bi]                        # [N]

        # Compute null stats across all neurons at once using rank correlation
        # (Spearman via rank transformation then Pearson of ranks)
        def rankdata_2d_cols(arr):
            """Rank each row of arr independently. Returns same shape."""
            out = np.zeros_like(arr, float)
            for i in range(arr.shape[0]):
                out[i] = arr[i].argsort().argsort() + 1
            return out

        # Rank z_perm once → [N_PERM, n_z]
        rz_perm    = rankdata_2d_cols(z_perm)
        rz_abs_perm = rankdata_2d_cols(absz_perm)
        rz_step    = np.arange(1, n_z+1, dtype=float)   # ranks of sorted z_steps

        null_stats = np.zeros((N_PERM, N))
        for ni in range(N):
            c = mat[:, ni]
            if np.any(np.isnan(c)):
                continue
            bl  = c[z0_idx]
            dev = np.abs(c - bl)

            # Ranks of FR curve and deviation (fixed across permutations)
            rc   = c.argsort().argsort() + 1       # ranks of FR
            rdev = dev.argsort().argsort() + 1     # ranks of |dev|

            # Pearson between permuted-z-ranks and FR-ranks = Spearman r of z_perm vs FR
            # [N_PERM] = rowwise pearson of rz_perm with rc
            def row_pearson(A, b):
                """Pearson r of each row of A with fixed vector b."""
                n  = b.shape[0]
                Am = A - A.mean(1, keepdims=True)
                bm = b - b.mean()
                num = (Am * bm).sum(1)
                den = np.sqrt((Am**2).sum(1) * (bm**2).sum() + 1e-30)
                return num / den

            r_mono_null = np.abs(row_pearson(rz_perm, rc))
            r_peak_null = row_pearson(rz_abs_perm, rdev)
            null_stats[:, ni] = np.maximum(r_mono_null, r_peak_null)

        # p-value: fraction of null stats >= observed
        P_PERM[bi] = (null_stats >= obs_stat[np.newaxis, :]).mean(0)

        n_sig_raw = (P_PERM[bi] < ALPHA_FDR).sum()
        print(f"  {bv:8s}: mean MD={MD[bi].mean():.3f}  "
              f"mean |MI|={np.abs(MI_signed[bi]).mean():.3f}  "
              f"|mono|={np.abs(MONO[bi]).mean():.3f}  "
              f"sig(raw)={n_sig_raw}/{N} ({100*n_sig_raw/N:.0f}%)")

    # ── FDR correction (Benjamini-Hochberg) ──────────────────────────────────
    p_flat    = P_PERM.ravel()
    rank_ord  = np.argsort(p_flat)
    bh_thresh = ALPHA_FDR * (np.arange(1, len(p_flat)+1) / len(p_flat))
    sig_flat  = p_flat[rank_ord] <= bh_thresh
    sig_corr  = np.zeros(len(p_flat), bool)
    last_sig  = np.where(sig_flat)[0]
    if len(last_sig) > 0:
        sig_corr[rank_ord[:last_sig[-1]+1]] = True
    SIG = sig_corr.reshape(len(bvars), N)

    any_sig = SIG.any(0)
    print(f"\nFDR-corrected: {any_sig.sum()}/{N} neurons with ≥1 significant bvar "
          f"({100*any_sig.mean():.0f}%)")
    for bi, bv in enumerate(bvars):
        print(f"  {bv:8s}: {SIG[bi].sum()}/{N} sig  "
              f"facilitated={( MI_signed[bi] > 0 ).sum()}  "
              f"suppressed={( MI_signed[bi] < 0 ).sum()}")

    # ── Save metrics pkl ──────────────────────────────────────────────────────
    metrics_out = {
        "MD": MD, "MI_signed": MI_signed, "MG": MG,
        "MONO": MONO, "PEAK": PEAK, "STAT": STAT,
        "P_PERM": P_PERM, "SIG": SIG,
        "bvars": bvars, "z_steps": z_steps, "N": N,
        "bw_mask": bw_mask, "nw_mask": nw_mask, "pred_cc": pred_cc,
    }
    with open(str(METRICS_DIR / "behavioral_tuning_metrics.pkl"), "wb") as f:
        pickle.dump(metrics_out, f)
    print(f"\nSaved metrics → {METRICS_DIR}/behavioral_tuning_metrics.pkl")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 1: MI bars + significance fractions
    # ══════════════════════════════════════════════════════════════════════════
    figure_style(7)
    fig1, axes1 = plt.subplots(1, 3, figsize=(13*_cm, 4.5*_cm), dpi=300)

    # Panel A: modulation depth per variable
    ax = axes1[0]
    x = np.arange(len(bvars))
    for bi, bv in enumerate(bvars):
        col = BEHAV_COLORS.get(bv, "#444")
        ax.bar(bi, MD[bi].mean(), 0.65, color=col, alpha=0.85,
               yerr=MD[bi].std()/np.sqrt(N),
               error_kw=dict(lw=0.8, capsize=2), zorder=3)
        ax.scatter(np.full(N, bi) + np.random.uniform(-0.2, 0.2, N),
                   MD[bi], s=3, color=col, alpha=0.25, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([bv for bv in bvars], fontsize=5.5, rotation=30, ha="right")
    ax.set_ylabel("Modulation depth", fontsize=5.5)
    ax.set_title("Behavioral modulation\ndepth (range/sum)", fontsize=6)
    sns.despine(ax=ax); ax.tick_params(labelsize=4.5)

    # Panel B: signed MI (direction)
    ax = axes1[1]
    for bi, bv in enumerate(bvars):
        col = BEHAV_COLORS.get(bv, "#444")
        mi = MI_signed[bi]
        ax.bar(bi, mi.mean(), 0.65, color=col, alpha=0.85,
               yerr=mi.std()/np.sqrt(N),
               error_kw=dict(lw=0.8, capsize=2), zorder=3)
        ax.scatter(np.full(N, bi) + np.random.uniform(-0.2, 0.2, N),
                   mi, s=3, color=col, alpha=0.25, zorder=2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([bv for bv in bvars], fontsize=5.5, rotation=30, ha="right")
    ax.set_ylabel("Signed MI (P90−P10)/neutral", fontsize=5.5)
    ax.set_title("Direction of modulation\n(+: facilitation, −: suppression)", fontsize=6)
    sns.despine(ax=ax); ax.tick_params(labelsize=4.5)

    # Panel C: significance fraction
    ax = axes1[2]
    sig_raw = [(P_PERM[bi] < ALPHA_FDR).mean() for bi in range(len(bvars))]
    sig_fdr = [SIG[bi].mean() for bi in range(len(bvars))]
    ax.bar(x - 0.18, sig_raw, 0.32,
           color=[BEHAV_COLORS.get(bv, "#444") for bv in bvars], alpha=0.6, label="uncorr.")
    ax.bar(x + 0.18, sig_fdr, 0.32,
           color=[BEHAV_COLORS.get(bv, "#444") for bv in bvars], alpha=1.0,
           edgecolor="k", lw=0.5, label="FDR")
    ax.axhline(ALPHA_FDR, color="gray", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([bv for bv in bvars], fontsize=5.5, rotation=30, ha="right")
    ax.set_ylabel("Fraction significant", fontsize=5.5)
    ax.set_title("Fraction of neurons\nsignificantly tuned", fontsize=6)
    ax.legend(fontsize=4.5, frameon=False); sns.despine(ax=ax); ax.tick_params(labelsize=4.5)

    fig1.suptitle("Behavioral modulation summary", fontsize=7)
    plt.tight_layout()
    fig1.savefig(OUT / "behav_mi_bars.pdf", bbox_inches="tight")
    fig1.savefig(OUT / "behav_mi_bars.jpg", dpi=200, bbox_inches="tight")
    plt.close(fig1)
    print(f"\nSaved → {OUT}/behav_mi_bars.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 2: Signed MI heatmap + cell-type bar
    # ══════════════════════════════════════════════════════════════════════════
    # Z-score MI within each variable, sort by cell type then total |MD|
    sort_within_ct = np.argsort(MD.sum(0))[::-1]
    ct_order = np.concatenate([np.where(bw_mask)[0], np.where(nw_mask)[0]])
    ct_sort  = ct_order[np.argsort(MD.sum(0)[ct_order])[::-1]]

    MI_zscore = np.zeros_like(MI_signed)
    for bi in range(len(bvars)):
        m = MI_signed[bi]; MI_zscore[bi] = (m - m.mean()) / (m.std() + 1e-8)

    figure_style(7)
    fig2 = plt.figure(figsize=(13*_cm, 6*_cm), dpi=300)
    gs = fig2.add_gridspec(1, 3, width_ratios=[0.3, 6, 2], wspace=0.05)
    ax_ct = fig2.add_subplot(gs[0])
    ax_hm = fig2.add_subplot(gs[1])
    ax_bv = fig2.add_subplot(gs[2])

    # Cell-type color bar
    ct_colors = np.zeros((N, 3))
    ct_colors[bw_mask] = [0.24, 0.60, 0.80]   # BW blue
    ct_colors[nw_mask] = [0.79, 0.29, 0.17]   # NW red
    ax_ct.imshow(ct_colors[ct_sort, :][np.newaxis].transpose(1, 0, 2),
                 aspect="auto", interpolation="nearest")
    ax_ct.set_xticks([]); ax_ct.set_ylabel("Neuron (BW→NW, sorted by total MD)", fontsize=5)
    ax_ct.set_yticks([]); ax_ct.set_title("CT", fontsize=5)

    # Heatmap
    im = ax_hm.imshow(MI_zscore[:, ct_sort].T, aspect="auto", cmap="RdBu_r",
                      vmin=-2.5, vmax=2.5, interpolation="nearest")
    # Significance dots
    for bi in range(len(bvars)):
        for ni_rank, ni in enumerate(ct_sort):
            if SIG[bi, ni]:
                ax_hm.plot(bi, ni_rank, ".", color="k", ms=1.2, alpha=0.6)
    ax_hm.set_xticks(range(len(bvars)))
    ax_hm.set_xticklabels(bvars, fontsize=5.5, rotation=30, ha="right")
    ax_hm.set_yticks([]); ax_hm.set_title("Signed MI z-scored (•=sig)", fontsize=6)
    plt.colorbar(im, ax=ax_hm, shrink=0.8, label="z-score")

    # BW vs NW fraction significant per variable
    sig_bw = [SIG[bi, bw_mask].mean() if n_bw > 0 else 0 for bi in range(len(bvars))]
    sig_nw = [SIG[bi, nw_mask].mean() if n_nw > 0 else 0 for bi in range(len(bvars))]
    y = np.arange(len(bvars))
    ax_bv.barh(y-0.2, sig_bw, 0.35, color="#3D9CCC", label=f"BW n={n_bw}")
    ax_bv.barh(y+0.2, sig_nw, 0.35, color="#C9492C", label=f"NW n={n_nw}")
    ax_bv.set_yticks(y); ax_bv.set_yticklabels(bvars, fontsize=5.5)
    ax_bv.set_xlabel("Frac. sig. (FDR)", fontsize=5.5)
    ax_bv.set_title("Cell-type\nsig. fraction", fontsize=6)
    ax_bv.legend(fontsize=4, frameon=False); sns.despine(ax=ax_bv)
    ax_bv.tick_params(labelsize=4.5)

    fig2.suptitle("Behavioral modulation heatmap", fontsize=7)
    fig2.savefig(OUT / "behav_modulation_heatmap.pdf", bbox_inches="tight")
    fig2.savefig(OUT / "behav_modulation_heatmap.jpg", dpi=200, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved → {OUT}/behav_modulation_heatmap.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 3: Parker-style tuning curves (population BW vs NW + top neurons)
    # ══════════════════════════════════════════════════════════════════════════
    figure_style(7)
    fig3, axes3 = plt.subplots(2, len(bvars),
                                figsize=(len(bvars)*3*_cm, 2*3.5*_cm), dpi=300)

    TOP_N = 5
    for bi, bv in enumerate(bvars):
        mat = FR[bv]; bl_z = mat[z0_idx]
        gain = mat / (bl_z[np.newaxis] + 1e-6)
        col  = BEHAV_COLORS.get(bv, "#444")
        top5 = np.argsort(MD[bi])[::-1][:TOP_N]

        # Row 0: individual top-N neurons
        ax = axes3[0, bi]
        for ni in top5:
            lw = 1.2 if SIG[bi, ni] else 0.6
            al = 1.0 if SIG[bi, ni] else 0.4
            ax.plot(z_steps, gain[:, ni], lw=lw, alpha=al, color=col)
        ax.axhline(1.0, color="gray", lw=0.4, ls=":"); ax.axvline(0, color="gray", lw=0.4, ls=":")
        ax.set_title(BEHAV_LABELS.get(bv, bv), fontsize=5.5, color=col)
        ax.set_ylabel("FR gain" if bi == 0 else "", fontsize=5)
        ax.tick_params(labelsize=4); sns.despine(ax=ax)

        # Row 1: population mean ± SEM, BW vs NW
        ax = axes3[1, bi]
        pop_m = np.nanmean(gain, 1); pop_se = np.nanstd(gain, 1)/np.sqrt(N)
        ax.fill_between(z_steps, pop_m-pop_se, pop_m+pop_se, alpha=0.2, color=col)
        ax.plot(z_steps, pop_m, "-o", color=col, ms=2.5, lw=1.2, label="all")
        if n_bw > 0:
            bw_m = np.nanmean(gain[:, bw_mask], 1)
            ax.plot(z_steps, bw_m, "--", color="#3D9CCC", lw=0.9, label="BW")
        if n_nw > 0:
            nw_m = np.nanmean(gain[:, nw_mask], 1)
            ax.plot(z_steps, nw_m, "--", color="#C9492C", lw=0.9, label="NW")
        ax.axhline(1.0, color="gray", lw=0.4, ls=":"); ax.axvline(0, color="gray", lw=0.4, ls=":")
        ax.set_xlabel("z-score", fontsize=5); ax.set_ylabel("FR gain" if bi == 0 else "", fontsize=5)
        if bi == 0: ax.legend(fontsize=4, frameon=False)
        ax.tick_params(labelsize=4); sns.despine(ax=ax)

    fig3.suptitle(f"Behavioral tuning curves — {N} neurons", fontsize=7, y=1.01)
    plt.tight_layout()
    fig3.savefig(OUT / "behav_tuning_curves.pdf", bbox_inches="tight")
    fig3.savefig(OUT / "behav_tuning_curves.jpg", dpi=200, bbox_inches="tight")
    plt.close(fig3)
    print(f"Saved → {OUT}/behav_tuning_curves.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 4: Cell-type detailed comparison (BW vs NW per variable)
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*65}")
    print("Cell-type analysis: BW vs NW")
    print(f"{'='*65}")

    figure_style(7)
    fig4, axes4 = plt.subplots(1, len(bvars), figsize=(len(bvars)*3*_cm, 4*_cm), dpi=300)

    for bi, bv in enumerate(bvars):
        col = BEHAV_COLORS.get(bv, "#444")
        mi_bw = MD[bi, bw_mask] if n_bw > 0 else np.array([np.nan])
        mi_nw = MD[bi, nw_mask] if n_nw > 0 else np.array([np.nan])
        stat, pval = (mannwhitneyu(mi_bw, mi_nw, alternative="two-sided")
                      if n_bw > 2 and n_nw > 2 else (np.nan, np.nan))
        star = ("****" if pval < 1e-4 else "***" if pval < 1e-3 else
                "**" if pval < 0.01 else "*" if pval < 0.05 else "ns")
        print(f"  {bv:8s}: BW={mi_bw.mean():.3f}  NW={mi_nw.mean():.3f}  "
              f"MWU p={pval:.3f} {star}")

        ax = axes4[bi]
        parts = ax.violinplot([mi_bw, mi_nw], positions=[0, 1],
                              showmedians=True, showextrema=False)
        for body, c in zip(parts["bodies"], ["#3D9CCC", "#C9492C"]):
            body.set_facecolor(c); body.set_alpha(0.75)
        # Add medians manually
        ax.plot([-0.25, 0.25], [np.median(mi_bw)]*2, color="#3D9CCC", lw=1.5)
        ax.plot([0.75, 1.25], [np.median(mi_nw)]*2, color="#C9492C", lw=1.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["BW", "NW"], fontsize=5.5)
        ax.set_ylabel("Mod. depth" if bi == 0 else "", fontsize=5)
        ax.set_title(f"{bv}\n{star}", fontsize=5.5, color=col)
        sns.despine(ax=ax); ax.tick_params(labelsize=4.5)

    fig4.suptitle("BW vs NW behavioral modulation depth", fontsize=7)
    plt.tight_layout()
    fig4.savefig(OUT / "behav_celltype.pdf", bbox_inches="tight")
    fig4.savefig(OUT / "behav_celltype.jpg", dpi=200, bbox_inches="tight")
    plt.close(fig4)
    print(f"Saved → {OUT}/behav_celltype.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 5: Behavioral correlation matrix (6×6 — arousal vs specific channels)
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*65}")
    print("Behavioral modulation correlation matrix (arousal vs specific channels?)")
    print(f"{'='*65}")

    # Spearman r between MI_signed[bv_i] and MI_signed[bv_j] across neurons
    from scipy.stats import spearmanr as sp
    corr_mat = np.eye(len(bvars))
    pval_mat = np.zeros((len(bvars), len(bvars)))
    for bi in range(len(bvars)):
        for bj in range(bi+1, len(bvars)):
            r, p = sp(MD[bi], MD[bj])
            corr_mat[bi, bj] = corr_mat[bj, bi] = r
            pval_mat[bi, bj] = pval_mat[bj, bi] = p
            star = "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"  {bvars[bi]:8s} × {bvars[bj]:8s}: r={r:+.3f}  p={p:.4f} {star}")

    figure_style(7)
    fig5, ax5 = plt.subplots(1, 1, figsize=(5.5*_cm, 5*_cm), dpi=300)
    im5 = ax5.imshow(corr_mat, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax5.set_xticks(range(len(bvars))); ax5.set_xticklabels(bvars, fontsize=5.5, rotation=30, ha="right")
    ax5.set_yticks(range(len(bvars))); ax5.set_yticklabels(bvars, fontsize=5.5)
    for bi in range(len(bvars)):
        for bj in range(len(bvars)):
            star = ("****" if pval_mat[bi,bj]<1e-4 else "***" if pval_mat[bi,bj]<1e-3 else
                    "**" if pval_mat[bi,bj]<0.01 else "*" if pval_mat[bi,bj]<0.05 else "")
            ax5.text(bj, bi, f"{corr_mat[bi,bj]:.2f}\n{star}", ha="center", va="center",
                     fontsize=3.5, color="w" if abs(corr_mat[bi,bj]) > 0.5 else "k")
    plt.colorbar(im5, ax=ax5, shrink=0.8, label="Spearman r")
    ax5.set_title("Behavioral modulation\ncorrelation matrix", fontsize=6)
    plt.tight_layout()
    fig5.savefig(OUT / "behav_corr_matrix.pdf", bbox_inches="tight")
    fig5.savefig(OUT / "behav_corr_matrix.jpg", dpi=200, bbox_inches="tight")
    plt.close(fig5)
    print(f"Saved → {OUT}/behav_corr_matrix.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 6: Per-mouse consistency
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*65}")
    print("Per-mouse consistency (are effects replicable across mice?)")
    print(f"{'='*65}")

    figure_style(7)
    fig6, axes6 = plt.subplots(1, len(bvars),
                                figsize=(len(bvars)*2.5*_cm, 4*_cm), dpi=300)

    mouse_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for bi, bv in enumerate(bvars):
        ax = axes6[bi]
        col = BEHAV_COLORS.get(bv, "#444")
        fid_means = []
        for fi, fid in enumerate(fids_all):
            mat_fid = FR_fid[bv][fid]  # [n_z, N_fid]
            md_fid = np.array([
                (mat_fid[:, ni].max() - mat_fid[:, ni].min()) /
                (mat_fid[:, ni].max() + mat_fid[:, ni].min() + 1e-8)
                for ni in range(mat_fid.shape[1])])
            m, se = md_fid.mean(), md_fid.std()/np.sqrt(len(md_fid))
            fid_means.append(m)
            ax.bar(fi, m, 0.6, color=mouse_colors[fi % 3], alpha=0.85,
                   yerr=se, error_kw=dict(lw=0.7, capsize=2))
            print(f"  {bv} {fid}: mean MD={m:.3f}±{se:.3f} (n={len(md_fid)})")
        cv_across = np.std(fid_means) / (np.mean(fid_means) + 1e-8)
        ax.set_xticks(range(len(fids_all)))
        ax.set_xticklabels([f[-12:-6] for f in fids_all], fontsize=4, rotation=30, ha="right")
        ax.set_ylabel("Mean MD" if bi == 0 else "", fontsize=5)
        ax.set_title(f"{bv}\nCV={cv_across:.2f}", fontsize=5.5, color=col)
        sns.despine(ax=ax); ax.tick_params(labelsize=4.5)

    fig6.suptitle("Per-mouse consistency of behavioral modulation", fontsize=7)
    plt.tight_layout()
    fig6.savefig(OUT / "behav_per_mouse.pdf", bbox_inches="tight")
    fig6.savefig(OUT / "behav_per_mouse.jpg", dpi=200, bbox_inches="tight")
    plt.close(fig6)
    print(f"Saved → {OUT}/behav_per_mouse.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 7: Behavioral MD vs prediction cc (are well-predicted neurons tuned?)
    # ══════════════════════════════════════════════════════════════════════════
    if pred_cc is not None and len(pred_cc) == N:
        print(f"\n{'='*65}")
        print("Behavioral MD vs model prediction cc")
        print(f"{'='*65}")
        total_md = MD.mean(0)
        r_total, p_total = pearsonr(pred_cc, total_md)
        print(f"  Total MD vs prediction cc: r={r_total:+.3f}  p={p_total:.4f}")
        for bi, bv in enumerate(bvars):
            r, p = pearsonr(pred_cc, MD[bi])
            print(f"  {bv:8s} MD vs cc: r={r:+.3f}  p={p:.4f}")

        figure_style(7)
        fig7, axes7 = plt.subplots(1, 2, figsize=(8*_cm, 4*_cm), dpi=300)
        ax = axes7[0]
        ax.scatter(pred_cc, total_md, s=8, c=[BEHAV_COLORS.get(bvars[dominant_bvar[ni]], "#444")
                                               for ni in range(N)], alpha=0.5)
        ax.set_xlabel("Model prediction cc", fontsize=5.5)
        ax.set_ylabel("Mean behavioral MD", fontsize=5.5)
        ax.set_title(f"Behavioral tuning vs\nprediction quality  r={r_total:+.3f}", fontsize=6)
        sns.despine(ax=ax); ax.tick_params(labelsize=4.5)

        ax = axes7[1]
        rs = [pearsonr(pred_cc, MD[bi])[0] for bi in range(len(bvars))]
        ps = [pearsonr(pred_cc, MD[bi])[1] for bi in range(len(bvars))]
        colors = [BEHAV_COLORS.get(bv, "#444") for bv in bvars]
        bars = ax.bar(range(len(bvars)), rs, color=colors, alpha=0.85)
        for bi, (r_val, p_val) in enumerate(zip(rs, ps)):
            if p_val < 0.05:
                ax.text(bi, r_val + 0.005 * np.sign(r_val), "*", ha="center",
                        fontsize=7, color="k")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(bvars)))
        ax.set_xticklabels(bvars, fontsize=5, rotation=30, ha="right")
        ax.set_ylabel("Pearson r (MD vs cc)", fontsize=5.5)
        ax.set_title("Per-variable: behavioral MD\ncorrelated with visual fit?", fontsize=6)
        sns.despine(ax=ax); ax.tick_params(labelsize=4.5)

        fig7.suptitle("Behavioral modulation vs model prediction quality", fontsize=7)
        plt.tight_layout()
        fig7.savefig(OUT / "behav_vs_predcc.pdf", bbox_inches="tight")
        fig7.savefig(OUT / "behav_vs_predcc.jpg", dpi=200, bbox_inches="tight")
        plt.close(fig7)
        print(f"Saved → {OUT}/behav_vs_predcc.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FIGURE 8: Behavior vs vision CV (matched per mouse)
    # ══════════════════════════════════════════════════════════════════════════
    if vis_cv_per_fid:
        vis_cv_all, beh_cv_all_max = [], []
        beh_cv_all = {bv: [] for bv in bvars}
        for fid in fids_all:
            if fid not in vis_cv_per_fid:
                continue
            v_cv = vis_cv_per_fid[fid]
            for bv in bvars:
                mat_f = FR_fid[bv][fid]
                beh_cv_all[bv].append(mat_f.std(0) / (mat_f.mean(0) + 1e-6))
            stacked = np.stack([beh_cv_all[bv][-1] for bv in bvars])
            beh_cv_all_max.append(stacked.max(0))
            vis_cv_all.append(v_cv)
        vis_cv_c   = np.concatenate(vis_cv_all)
        beh_cv_c   = np.concatenate(beh_cv_all_max)
        for bv in bvars:
            beh_cv_all[bv] = np.concatenate(beh_cv_all[bv])
        ratio = beh_cv_c / (vis_cv_c + 1e-6)
        N_m = len(vis_cv_c)
        print(f"\n{'='*65}")
        print(f"Behavior vs Vision CV (N={N_m} matched neurons)")
        print(f"{'='*65}")
        print(f"  Behavioral CV (max): {beh_cv_c.mean():.3f}±{beh_cv_c.std():.3f}")
        print(f"  Visual CV:           {vis_cv_c.mean():.3f}±{vis_cv_c.std():.3f}")
        print(f"  Ratio beh/vis:       {ratio.mean():.3f}±{ratio.std():.3f}")
        print(f"  beh CV > vis CV: {(beh_cv_c>vis_cv_c).sum()}/{N_m} ({(beh_cv_c>vis_cv_c).mean():.0%})")
        for bv in bvars:
            ri = beh_cv_all[bv] / (vis_cv_c + 1e-6)
            print(f"  {bv:8s}: beh_CV={beh_cv_all[bv].mean():.3f}  ratio={ri.mean():.3f}")

        figure_style(7)
        fig8, axes8 = plt.subplots(1, 3, figsize=(12*_cm, 4.5*_cm), dpi=300)
        ax = axes8[0]
        ax.scatter(vis_cv_c, beh_cv_c, s=8, alpha=0.4, color="steelblue")
        lim = max(vis_cv_c.max(), beh_cv_c.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=0.5)
        ax.set_xlabel("Visual CV", fontsize=5.5); ax.set_ylabel("Behavioral CV (best)", fontsize=5.5)
        ax.set_title(f"Behavior vs Vision variance\n({N_m} neurons)", fontsize=6)
        ax.set_aspect("equal"); sns.despine(ax=ax); ax.tick_params(labelsize=4.5)
        ax = axes8[1]
        ax.hist(ratio, bins=20, color="#44546A", edgecolor="w")
        ax.axvline(1.0, color="red", lw=0.8, ls="--", label="equal")
        ax.axvline(ratio.mean(), color="orange", lw=0.8, label=f"mean={ratio.mean():.2f}")
        ax.set_xlabel("Behavioral/Visual CV", fontsize=5.5)
        ax.legend(fontsize=4.5, frameon=False); sns.despine(ax=ax); ax.tick_params(labelsize=4.5)
        ax = axes8[2]
        data_v = [beh_cv_all[bv] for bv in bvars]
        parts = ax.violinplot(data_v, positions=np.arange(len(bvars)),
                              showmedians=True, showextrema=False)
        for bi, body in enumerate(parts["bodies"]):
            body.set_facecolor(BEHAV_COLORS.get(bvars[bi], "#444")); body.set_alpha(0.75)
        ax.axhline(vis_cv_c.mean(), color="gray", lw=0.8, ls="--",
                   label=f"vis={vis_cv_c.mean():.3f}")
        ax.set_xticks(range(len(bvars))); ax.set_xticklabels(bvars, fontsize=5, rotation=30, ha="right")
        ax.set_ylabel("Behavioral CV", fontsize=5.5)
        ax.legend(fontsize=4.5, frameon=False); sns.despine(ax=ax); ax.tick_params(labelsize=4.5)
        fig8.suptitle("Behavioral vs Visual modulation strength", fontsize=7)
        plt.tight_layout()
        fig8.savefig(OUT / "behav_vs_vision_cv.pdf", bbox_inches="tight")
        fig8.savefig(OUT / "behav_vs_vision_cv.jpg", dpi=200, bbox_inches="tight")
        plt.close(fig8)
        print(f"Saved → {OUT}/behav_vs_vision_cv.pdf")

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL SUMMARY TABLE
    # ══════════════════════════════════════════════════════════════════════════
    dominant_bvar = MD.argmax(0)

    print(f"\n{'='*80}")
    print("BEHAVIORAL TUNING SUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Variable':10s} | {'% sig':>6} | {'% fac':>6} | {'% sup':>6} | "
          f"{'Med MD':>7} | {'|mono|':>7} | {'BW>NW?':>7} | {'Mouse CV':>9}")
    print("-"*80)

    si_rec = []
    for bi, bv in enumerate(bvars):
        n_sig     = SIG[bi].sum()
        n_fac     = (MI_signed[bi] > 0).sum()
        n_sup     = (MI_signed[bi] < 0).sum()
        med_md    = np.median(MD[bi])
        mono_med  = np.median(np.abs(MONO[bi]))
        bw_md     = MD[bi, bw_mask].mean() if n_bw > 0 else np.nan
        nw_md     = MD[bi, nw_mask].mean() if n_nw > 0 else np.nan
        bw_gt_nw  = "BW>NW" if bw_md > nw_md else "NW>BW"
        # Per-mouse CV (consistency)
        fid_mds = [FR_fid[bv][fid][:, :].std(0).mean() for fid in fids_all]
        mouse_cv = np.std(fid_mds) / (np.mean(fid_mds) + 1e-8)

        inc_si = (n_sig/N > 0.1 or med_md > 0.1) and mouse_cv < 0.5
        si_rec.append("YES" if inc_si else "—")
        print(f"{bv:10s} | {100*n_sig/N:5.1f}% | {100*n_fac/N:5.1f}% | "
              f"{100*n_sup/N:5.1f}% | {med_md:7.3f} | {mono_med:7.3f} | "
              f"{bw_gt_nw:>7} | {mouse_cv:8.2f} | SI: {si_rec[-1]}")

    print(f"\nTotal neurons: {N}  (BW={n_bw}, NW={n_nw})")
    print(f"Neurons with ≥1 significant variable: {any_sig.sum()}/{N} ({any_sig.mean():.0%})")
    print(f"\nAll figures saved to {OUT.resolve()}")



if __name__ == "__main__":
    main()
