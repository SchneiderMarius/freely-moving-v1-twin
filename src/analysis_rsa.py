"""RSA helpers (Figure 5 — Allen RSA): representational dissimilarity matrices + RSA correlation.

Centralizes the correlation-distance RDM construction and the Spearman RSA between two RDMs so the
figure notebook can build the example-session RDMs (panel B) and reconcile RSA values without inline
computation. Mirrors the canonical implementation in `pipeline/allen_rsa.py` (`_compute_rdm`,
`rsa_correlation`). The headline RSA values themselves are precomputed and loaded from
`results/<ARCH>/allen_rsa/`; this module is for the example-session RDM visualizations + checks.
"""
import numpy as np
from scipy.stats import spearmanr


def compute_correlation_rdm(X, n_sub=120, subsample=5):
    """Correlation-distance RDM.

    X : [n_neurons, n_bins] or [n_bins, n_neurons] (auto-oriented to [n_bins, n_neurons]).
    Subsamples to at most `n_sub` time bins (every `subsample`-th), mean-centers and L2-normalizes
    each bin's population vector, and returns ``1 - cosine`` = correlation distance ∈ [0, 2],
    shape [n_bins_sub, n_bins_sub]. Identical to the RDM used by pipeline/allen_rsa.py.
    """
    X = np.asarray(X, float)
    if X.shape[0] < X.shape[1]:
        X = X.T  # -> [n_bins, n_neurons]
    idxs = np.arange(0, X.shape[0], subsample)[:n_sub]
    Xs = X[idxs].astype(float)
    Xs -= Xs.mean(1, keepdims=True)
    Xs /= np.maximum(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-10)
    return 1.0 - np.clip(Xs @ Xs.T, -1.0, 1.0)


def rsa_correlation(rdm1, rdm2):
    """Spearman rank correlation between the upper triangles (k=1) of two RDMs. Returns (rho, p)."""
    iu = np.triu_indices_from(np.asarray(rdm1), k=1)
    rho, p = spearmanr(np.asarray(rdm1)[iu], np.asarray(rdm2)[iu])
    return float(rho), float(p)
