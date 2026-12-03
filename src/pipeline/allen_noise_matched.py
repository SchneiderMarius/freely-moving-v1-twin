"""Noise-matched twin vs Allen pseudo-mice — the decisive fairness test for Figure 5.

The neuron-subsampling curve (_rsa_neuron_subsampling.py) showed unit COUNT is not what gives the
twin its edge over inter-mouse: at matched N=72 the gap is +0.0358 vs +0.0394 unmatched. What it
DID show is a large reliability asymmetry at matched N — twin RDM split-half 0.793 vs sessions
0.490 at N=50 — i.e. the twin is deterministic and the recordings are not.

This script removes both remaining asymmetries:
  1. NOISE  — Poisson-resample the twin's predicted rates at each session's actual repeat count,
              trial-average exactly as the recorded data are averaged, then rebuild the RDM.
  2. POOLING— compare against Allen "pseudo-mice": 223 units pooled from sessions != k, matching
              the twin's pooled 223-neuron pseudo-population (all sessions view the SAME movie, so
              cross-session unit pooling is well defined). Precedent: Takeda et al. 2024/2025
              pseudo-mice; Nayebi et al. 2023 compare a held-out animal to a pseudo-population
              aggregated over the remaining animals rather than pairwise.

VERIFICATION (the gate): the noise-matched twin's RDM split-half reliability must land near the
sessions' at matched N. If it stays well above, Poisson under-matches the real noise (cortical
spiking is over-dispersed, Fano > 1) and the variance must be scaled up until it does. The achieved
reliability is reported either way.

STATISTIC (see REVIEW/rsa_methods_plan.md §3.4): everything here is PER-SESSION —
`mean_k corr(P, RDM_k)` with the target a single noisy session. Do not compare these numbers to
`corr(twin, mean RDM)` = 0.5634, which has a low-noise target.

Reads stored results only. No GPU, no refit.
"""
import os
import sys
import glob
import json

import numpy as np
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
    METRIC, DT = "correlation", 0.049
    N_SKIP_EDGE, PREDICT_OFFSET, TEMPORAL_SUBSAMPLE = 4, 1, 5
    K = 30                     # resampling draws
    N_POOL = 223               # pseudo-mouse size = twin size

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


    # ── data ──────────────────────────────────────────────────────────────────────────────
    z = np.load(cfg.rsa_dir / "model_predictions.npz")
    twin = np.concatenate([z[f][model_sub] for f in z.files], axis=1)      # [n_cond, 223] Hz
    sessions, sids, ntrials = [], [], []
    for p in sorted(glob.glob(str(cfg.allen_dir / "session_*_responses_hz_responsive.npy"))):
        sid = os.path.basename(p).split("_")[1]
        sessions.append(np.load(p).T[allen_sub])                            # [n_cond, units] Hz
        sids.append(sid)
        ntrials.append(int(meta["sessions"][sid]["n_trials"]))
    full_rdms = [rdm(s) for s in sessions]
    nunits = np.array([s.shape[1] for s in sessions])
    ntrials = np.array(ntrials)
    # UNITS: model_predictions.npz holds SPIKE COUNTS PER BIN, not Hz. Verified: twin mean 0.415
    # counts/bin / DT = 8.64 Hz vs Allen 9.07 Hz (ratio 21.87 ~ 1/DT = 20.83). An earlier version of
    # this script multiplied by DT again, making lambda ~20x too small and collapsing the Poisson
    # reliability to 0.003. Same counts-vs-Hz trap as the fr_mean bug elsewhere in this project.
    twin_counts = np.clip(twin, 0, None)          # expected counts per bin == Poisson lambda
    print(f"twin {twin.shape} counts/bin range [{twin.min():.3f}, {twin.max():.2f}] "
          f"= {twin.mean() / DT:.2f} Hz mean")
    print(f"{len(sessions)} sessions | units {nunits.min()}-{nunits.max()} (median "
          f"{int(np.median(nunits))}) | repeats {ntrials.min()}-{ntrials.max()} | "
          f"Allen mean {np.mean([s.mean() for s in sessions]):.2f} Hz")


    def poisson_match(lam_counts, n_trials, fano=1.0):
        """Trial-averaged Poisson (optionally over-dispersed) resample, returned in counts per bin.

        lam_counts is ALREADY the expected count per bin, so it is lambda directly. Draw n_trials
        Poisson counts per bin and average, mirroring how the recorded data are built
        (pipeline/allen_extract.py sums over repeats then divides by n_trials). Output stays in counts —
        correlation distance is scale-invariant, so no conversion to Hz is needed.

        fano > 1 scales the sampling deviation to emulate cortical over-dispersion while preserving
        the mean, for use if plain Poisson under-matches session reliability.
        """
        lam = lam_counts
        counts = RNG.poisson(lam[None] * np.ones((n_trials, 1, 1))).mean(0)
        if fano != 1.0:
            counts = lam + (counts - lam) * np.sqrt(fano)
        return np.clip(counts, 0, None)


    # ══ 1. VERIFICATION — does Poisson matching reproduce session-like reliability? ═══════
    print("\n=== 1. VERIFICATION: RDM split-half reliability at matched N (disjoint neuron halves) ===")
    print(f"{'N':>5s} {'twin (clean)':>14s} {'twin (Poisson)':>16s} {'sessions':>12s}")
    ver = {}
    for N in (20, 30, 40, 50):
        idx = RNG.choice(twin_counts.shape[1], 2 * N, replace=False)
        clean = [rsa(rdm(twin_counts[:, i[:N]]), rdm(twin_counts[:, i[N:]]))
                 for i in (RNG.choice(twin_counts.shape[1], 2 * N, replace=False) for _ in range(K))]
        noisy = []
        for _ in range(K):
            i = RNG.choice(twin_counts.shape[1], 2 * N, replace=False)
            t = poisson_match(twin_counts[:, i], int(np.median(ntrials)))
            noisy.append(rsa(rdm(t[:, :N]), rdm(t[:, N:])))
        sess = []
        for S in sessions:
            if 2 * N <= S.shape[1]:
                sess += [rsa(rdm(S[:, i[:N]]), rdm(S[:, i[N:]]))
                         for i in (RNG.choice(S.shape[1], 2 * N, replace=False) for _ in range(5))]
        ver[N] = dict(clean=float(np.mean(clean)), poisson=float(np.mean(noisy)),
                      sessions=float(np.mean(sess)) if sess else None, n_sess_draws=len(sess))
        sv = f"{np.mean(sess):.3f}" if sess else "  --"
        print(f"{N:5d} {np.mean(clean):14.3f} {np.mean(noisy):16.3f} {sv:>12s}")
    n50 = ver.get(50, {})
    if n50.get("sessions"):
        gap = n50["poisson"] - n50["sessions"]
        print(f"\n  at N=50: Poisson-matched twin {n50['poisson']:.3f} vs sessions "
              f"{n50['sessions']:.3f}  (gap {gap:+.3f})")
        print("  -> " + ("MATCHED (|gap| < 0.05): plain Poisson reproduces session-like noise."
                         if abs(gap) < 0.05 else
                         "UNDER-MATCHED: real spiking is over-dispersed; a Fano>1 variant is needed "
                         "before the main result can be called noise-matched."))

    # ══ 2. MAIN — noise-matched twin vs Allen pseudo-mice, per held-out session ═══════════
    print("\n=== 2. PER-SESSION comparison against each held-out session k ===")
    print("   twin_clean   : twin as-is (223, deterministic)")
    print("   twin_poisson : twin Poisson-resampled at session k's repeat count")
    print("   pseudo_mouse : 223 units pooled from sessions != k")
    print("   one_mouse    : a single other session (the classic inter-mouse quantity)")
    res = {k: [] for k in ("twin_clean", "twin_poisson", "pseudo_mouse", "one_mouse")}
    for k, (S, tgt) in enumerate(zip(sessions, full_rdms)):
        others = [j for j in range(len(sessions)) if j != k]
        pool = np.concatenate([sessions[j] for j in others], axis=1)
        res["twin_clean"].append(rsa(rdm(twin_counts), tgt))
        tp, pm, om = [], [], []
        for _ in range(K):
            tp.append(rsa(rdm(poisson_match(twin_counts, ntrials[k])), tgt))
            pm.append(rsa(rdm(pool[:, RNG.choice(pool.shape[1], N_POOL, replace=False)]), tgt))
            om.append(rsa(rdm(sessions[RNG.choice(others)]), tgt))
        res["twin_poisson"].append(float(np.mean(tp)))
        res["pseudo_mouse"].append(float(np.mean(pm)))
        res["one_mouse"].append(float(np.mean(om)))
    for k in res:
        res[k] = np.asarray(res[k], float)

    print(f"\n{'quantity':16s} {'mean':>8s} {'sd':>7s}")
    for k in ("twin_clean", "twin_poisson", "pseudo_mouse", "one_mouse"):
        print(f"{k:16s} {res[k].mean():8.4f} {res[k].std():7.4f}")

    print("\n--- paired Wilcoxon across the 26 sessions ---")
    pairs = [("twin_poisson", "pseudo_mouse"), ("twin_poisson", "one_mouse"),
             ("twin_clean", "pseudo_mouse"), ("twin_clean", "one_mouse")]
    stats = {}
    for a, b in pairs:
        d = res[a] - res[b]
        p = wilcoxon(res[a], res[b]).pvalue
        stats[f"{a}_vs_{b}"] = dict(diff=float(d.mean()), p=float(p),
                                    n_higher=int((d > 0).sum()), n=len(d))
        print(f"  {a:14s} vs {b:14s}: diff={d.mean():+.4f}  p={p:.4g}  "
              f"({int((d > 0).sum())}/{len(d)})")

    out = cfg.rsa_dir / "noise_matched_pseudomouse.json"
    json.dump(dict(statistic="PER-SESSION mean_k corr(P, RDM_k); target = single noisy session. "
                             "NOT comparable to corr(twin, mean RDM)=0.5634 (vs-mean-RDM level).",
                   K=K, n_pool=N_POOL, session_ids=sids, n_units=nunits.tolist(),
                   n_trials=ntrials.tolist(), verification=ver,
                   means={k: float(v.mean()) for k, v in res.items()},
                   per_session={k: v.tolist() for k, v in res.items()}, tests=stats),
              open(out, "w"), indent=2)
    print(f"\nsaved -> {out}")
    print("\nREAD: the fair test is twin_poisson vs pseudo_mouse — both 223-dimensional, both with "
          "session-like noise, both against the same held-out session. If the twin still leads there, "
          "the advantage is representational and not an artifact of determinism or pooling.")



if __name__ == "__main__":
    main()
