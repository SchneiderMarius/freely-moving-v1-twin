"""Multi-seed robustness of the Fig-4 locomotion gain-vs-SF effect, on the PUBLISHED metric.

Earlier multi-seed numbers used the coarse behaviour x visual grid (preferred orientation,
contrast 0.714, 3 SFs, speed clamped to z=+-2). That is NOT how Figure 4 defines the result. This
script replicates `panel_loco_gain_vs_sf` (figure4_visual_modulation.ipynb cell 22) EXACTLY:

    orientation-AVERAGED responses, MAX contrast, all 11 non-zero SFs,
    states speed_stationary -> speed_running,
    gain = clip(R_run,0) / (clip(R_stat,0) + 1e-3),
    median + IQR across the band-pass neurons defined from the canonical stationary tuning.

Five independent training runs (canonical, a seed-0 reproduction, and seeds 1-3), all of which
converged to equivalent prediction accuracy (raw 0.3090-0.3147). Training is NON-deterministic
(the seed-0 rerun did not reproduce canonical), so these are five draws from run-to-run
variability rather than a seed sweep.

Reads stored replay outputs only. No GPU.
"""
import os
import sys
import json
import pickle

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from config import cfg
from plot_utils import figure_style, _cm, save_panel, load_neuron_mask, COL_LOCOMOTION

figure_style(7)
ARCH = cfg.ARCHITECTURE_NAME
OUT = os.path.join(_root, "figures", ARCH, "explore", "fig4_multiseed")
os.makedirs(OUT, exist_ok=True)
# The JSON is a figure INPUT (figure4_visual_modulation.ipynb reads it), so it belongs
# in results/, not in a throwaway explore/ directory. The diagnostic panel stays here.
RESOUT = os.path.join(_root, "results", ARCH, "multiseed")
os.makedirs(RESOUT, exist_ok=True)

RUNS = [("canonical", "grating_replay"), ("seed0 repro", "grating_replay_seed0_repro"),
        ("seed 1", "grating_replay_seed1"), ("seed 2", "grating_replay_seed2"),
        ("seed 3", "grating_replay_seed3")]

# band-pass mask: canonical stationary tuning, identical for every run (as in the paper panel)
good, _ = load_neuron_mask(verbose=False)
T = pickle.load(open(cfg.tuning_dir / "tuning_all_states.pkl", "rb"))["metrics"]["speed_stationary"]
BP = (good & np.asarray(T["sf_ok"], bool) & ~np.asarray(T["sf_is_lp"], bool)
      & (np.asarray(T["lp_ratio"], float) < cfg.LP_THRESHOLD))
print(f"band-pass neurons: {int(BP.sum())}")


def orient_avg(D, oris, sfs, mc):
    """Exactly figure4 cell 22's `_rsf`: orientation-averaged, max contrast -> [N_neurons, n_sf]."""
    out = []
    for fid in cfg.FILE_IDS:
        d = D[fid]
        a = np.array([[d[(oo, sf, mc)] for sf in sfs] for oo in oris]).mean(0)   # [n_sf, N]
        out.append(a.T)
    return np.concatenate(out, 0)


res, curves = {}, {}
for name, sub in RUNS:
    gd = cfg.results_dir / ARCH / sub
    ps, pr = gd / "grating_mean_speed_stationary.pkl", gd / "grating_mean_speed_running.pkl"
    if not (ps.exists() and pr.exists()):
        print(f"[{name}] missing replay files — skipping")
        continue
    St, Ru = pickle.load(open(ps, "rb")), pickle.load(open(pr, "rb"))
    keys = list(St[cfg.FILE_IDS[0]].keys())
    sfs = sorted(set(k[1] for k in keys if k[1] > 0))
    mc = sorted(set(k[2] for k in keys))[-1]
    oris = sorted(set(k[0] for k in keys))
    Rs, Rr = orient_avg(St, oris, sfs, mc), orient_avg(Ru, oris, sfs, mc)
    gain = np.clip(Rr, 0, None) / (np.clip(Rs, 0, None) + 1e-3)
    g = gain[BP]
    med = np.nanmedian(g, 0)
    cpd = np.array(sfs) / 120.0
    # high-vs-low SF contrast, per neuron, on the same orientation-averaged gains
    d = g[:, -1] - g[:, 0]
    d = d[np.isfinite(d)]
    p = wilcoxon(d, alternative="greater").pvalue
    curves[name] = (cpd, med, np.nanpercentile(g, 25, 0), np.nanpercentile(g, 75, 0))
    res[name] = dict(cpd=cpd.tolist(), median_gain=med.tolist(),
                     gain_lowSF=float(med[0]), gain_highSF=float(med[-1]),
                     delta_high_minus_low=float(np.median(d)), p_one_sided=float(p),
                     n=int(d.size), monotone_increasing=bool(np.all(np.diff(med) > -0.02)))
    print(f"\n[{name}]  n_sf={len(sfs)}  SF {cpd[0]:.4f}-{cpd[-1]:.3f} cpd")
    print("   median gain: " + "  ".join(f"{v:.2f}" for v in med))
    print(f"   low {med[0]:.3f} -> high {med[-1]:.3f} | per-neuron Δ={np.median(d):+.3f} "
          f"p={p:.2e} {'YES' if p < 0.05 and np.median(d) > 0 else 'no'}")

# ── figure: all runs overlaid ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.4 * _cm, 4.8 * _cm), constrained_layout=True)
cols = [COL_LOCOMOTION, "#8C6BB1", "#4E9F50", "#D1834A", "#5B8DB8"]
for (name, _), c in zip(RUNS, cols):
    if name not in curves:
        continue
    cpd, med, lo, hi = curves[name]
    if name == "canonical":
        ax.fill_between(cpd, lo, hi, color=c, alpha=0.18, zorder=1)
    ax.plot(cpd, med, "-o", ms=2.6, lw=1.2 if name == "canonical" else 0.9,
            color=c, label=name, alpha=1.0 if name == "canonical" else 0.85, zorder=3)
ax.axhline(1, color="k", lw=0.5, ls=":")
ax.set_xscale("log")
ax.set_xlabel("spatial frequency [cpd]", fontsize=7)
ax.set_ylabel("locomotion gain (run/stat)", fontsize=7)
ax.set_title("Fig-4 gain vs SF — 5 independent training runs", fontsize=7)
ax.legend(fontsize=4.6, frameon=False, loc="upper left")
ax.tick_params(labelsize=6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save_panel(fig, OUT, "panel_multiseed_gain_vs_sf", close=False)

json.dump(res, open(os.path.join(RESOUT, "multiseed_gain_vs_sf.json"), "w"), indent=2)
print(f"\nsaved -> {OUT}")
ok = [n for n, v in res.items() if v["p_one_sided"] < 0.05 and v["delta_high_minus_low"] > 0]
mono = [n for n, v in res.items() if v["monotone_increasing"]]
print(f"\nSUMMARY: high-SF gain > low-SF gain significantly in {len(ok)}/{len(res)} runs "
      f"({', '.join(ok)})")
print(f"         gain increases monotonically with SF in {len(mono)}/{len(res)} runs")
