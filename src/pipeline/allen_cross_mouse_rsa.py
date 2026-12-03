"""
pipeline/allen_cross_mouse_rsa.py
===========================
Compute pairwise Allen-to-Allen (inter-mouse) RSA distribution
and test whether model RSA falls within it.

Inter-mouse RSA is per-session: every Allen session with a synced
response file contributes one RDM, and all session pairs are compared
(C(n_sessions, 2) pairs). The trained-model RSA distribution is read
from allen_rsa_results.pkl ("rsa_model_vs_allen", one rho per session),
so both sides of the Mann-Whitney test live in the same vintage.

Produces results/<ARCH>/allen_rsa/cross_mouse_rsa.pkl. Run in: v1twin conda env.

History: originally allen_cross_mouse_rsa.py (REF root). Brought into the
project 2026-05-28 to regenerate cross_mouse_rsa.pkl on the Mac against the
full 26-session Allen data (single vintage with allen_rsa_results.pkl, 20:50).
The prior pkl (Apr 14 03:17) was a partial run: 10 sessions / 45 pairs and only
5 model_rhos. Two edits vs the REF original: (1) project path-bootstrap so
src/config is importable; (2) removed an unused `clip_frame_indices.npy` load
(it was loaded but never referenced).
"""
import numpy as np
import pickle
import json
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, mannwhitneyu, rankdata

import sys, os
# This module lives in src/pipeline/, so _root resolves two levels up to the repository
# root -- the scripts use it for data paths as well as for sys.path.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "src"))
from config import cfg



def main():
    ALLEN_DIR = cfg.allen_dir
    RSA_DIR   = cfg.rsa_dir
    RSA_DIR.mkdir(parents=True, exist_ok=True)

    TEMPORAL_SUBSAMPLE = 5
    N_SKIP_EDGE = 4
    PREDICT_OFFSET = 1

    # Load metadata
    with open(ALLEN_DIR / "metadata.json") as f:
        meta = json.load(f)
    session_ids = list(meta.get("sessions", {}).keys())
    n_bins = meta.get("n_time_bins", 612)
    print(f"Sessions: {len(session_ids)}")
    print(f"Session IDs: {session_ids}")

    # Load Allen responses (responsive units)
    allen_resp = {}
    for sid in session_ids:
        p = ALLEN_DIR / f"session_{sid}_responses_hz_responsive.npy"
        if p.exists():
            allen_resp[sid] = np.load(p)
            print(f"  {sid}: {allen_resp[sid].shape[0]} units × {allen_resp[sid].shape[1]} bins")

    # Compute RDM for each session
    n_aligned = n_bins - N_SKIP_EDGE - PREDICT_OFFSET
    subsample = np.arange(0, n_aligned, TEMPORAL_SUBSAMPLE)
    allen_bins = (np.arange(N_SKIP_EDGE, n_bins - PREDICT_OFFSET) + PREDICT_OFFSET)[subsample]

    def compute_rdm_flat(resp_matrix, bins):
        R = resp_matrix
        if R.shape[0] < R.shape[1]:
            R = R.T
        R_sub = R[bins]
        rdm = squareform(pdist(R_sub, metric='correlation'))
        triu = np.triu_indices_from(rdm, k=1)
        return rdm, rdm[triu]

    allen_rdms   = {}
    allen_rdm_flat = {}
    for sid in session_ids:
        if sid not in allen_resp:
            continue
        rdm, flat = compute_rdm_flat(allen_resp[sid], allen_bins)
        allen_rdms[sid]   = rdm
        allen_rdm_flat[sid] = flat

    print(f"\nComputed {len(allen_rdms)} Allen RDMs")

    # ── Inter-mouse RSA: all pairwise Allen-to-Allen ──────────────────────────
    sids = list(allen_rdms.keys())
    n_sess = len(sids)
    inter_mouse_rhos = []
    inter_mouse_pairs = []

    print("\n--- Allen inter-session (inter-mouse) RSA ---")
    for i in range(n_sess):
        for j in range(i+1, n_sess):
            rho, p = spearmanr(allen_rdm_flat[sids[i]], allen_rdm_flat[sids[j]])
            inter_mouse_rhos.append(rho)
            inter_mouse_pairs.append((sids[i], sids[j]))
            print(f"  {sids[i]} vs {sids[j]}: r = {rho:.4f}, p = {p:.2e}")

    im_mean = np.mean(inter_mouse_rhos)
    im_std  = np.std(inter_mouse_rhos)
    im_lo   = np.percentile(inter_mouse_rhos, 5)
    im_hi   = np.percentile(inter_mouse_rhos, 95)
    print(f"\n  Inter-mouse RSA: mean={im_mean:.4f} ± {im_std:.4f}")
    print(f"  90% range: [{im_lo:.4f}, {im_hi:.4f}]")

    # ── Load existing model results ───────────────────────────────────────────
    rsa_path = RSA_DIR / "allen_rsa_results.pkl"
    if rsa_path.exists():
        with open(rsa_path, "rb") as f:
            trained = pickle.load(f)
        model_rhos = list(trained["rsa_model_vs_allen"].values())
        model_mean = np.mean(model_rhos)
        model_std  = np.std(model_rhos)
        print(f"\n--- Trained model RSA ---")
        print(f"  Mean = {model_mean:.4f} ± {model_std:.4f}")
        for sid, r in trained["rsa_model_vs_allen"].items():
            print(f"  Session {sid}: r = {r:.4f}")

        # ── Is model RSA within inter-mouse distribution? ─────────────────────
        # Mann-Whitney: is model distribution indistinguishable from inter-mouse?
        stat, p_mw = mannwhitneyu(model_rhos, inter_mouse_rhos, alternative='two-sided')
        print(f"\n  Mann-Whitney (model vs inter-mouse): p = {p_mw:.4f}")
        if p_mw > 0.05:
            print(f"  → Model RSA is NOT significantly different from inter-mouse RSA (p={p_mw:.3f})")
            print(f"     = Model indistinguishable from real mice")
        else:
            print(f"  → Model RSA IS significantly different (p={p_mw:.3f})")
            if model_mean < im_mean:
                print(f"     = Model below inter-mouse distribution")
            else:
                print(f"     = Model above inter-mouse distribution")

        # What fraction of inter-mouse pairs does model RSA exceed?
        pct_above = (model_mean > np.array(inter_mouse_rhos)).mean() * 100
        print(f"  Model mean RSA exceeds {pct_above:.0f}% of inter-mouse pairs")

        # Untrained comparison
        if "rsa_untrained_vs_allen" in trained:
            untrained_rhos = list(trained["rsa_untrained_vs_allen"].values())
            unt_mean = np.mean(untrained_rhos)
            _, p_unt_im = mannwhitneyu(untrained_rhos, inter_mouse_rhos, alternative='two-sided')
            print(f"\n  Untrained model RSA: {unt_mean:.4f}")
            print(f"  Mann-Whitney (untrained vs inter-mouse): p = {p_unt_im:.4f}")
            pct_unt = (unt_mean > np.array(inter_mouse_rhos)).mean() * 100
            print(f"  Untrained exceeds {pct_unt:.0f}% of inter-mouse pairs")

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "inter_mouse_rhos":  inter_mouse_rhos,
        "inter_mouse_pairs": inter_mouse_pairs,
        "inter_mouse_mean":  im_mean,
        "inter_mouse_std":   im_std,
        "inter_mouse_lo5":   im_lo,
        "inter_mouse_hi95":  im_hi,
        "model_rhos":        model_rhos if rsa_path.exists() else [],
        "model_mean":        model_mean if rsa_path.exists() else None,
        "mw_p_model_vs_inter_mouse": p_mw if rsa_path.exists() else None,
    }
    out = RSA_DIR / "cross_mouse_rsa.pkl"
    with open(out, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved → {out}")



if __name__ == "__main__":
    main()
