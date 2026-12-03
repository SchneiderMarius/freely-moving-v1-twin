# GLM comparison: input preparation

The GLM baseline in Figure 5 is the published visual-input GLM of Parker et al. (2022), fit with
the authors' own implementation:

    https://github.com/nielllab/pytorchGLM

These scripts are **not** modules of this package. They run inside a checkout of `pytorchGLM`
(two of them import `main.fit_GLM` directly) and condition the public Dryad release into the
format that implementation expects. They are included here so the GLM comparison is traceable.

| script | what it does |
|---|---|
| `make_clean.py` | drops `top_pts_interp` (nested group, breaks `np.isnan`) and the unused 8.3 GB `model_eye_vid`; no numeric changes |
| `make_keep.py` | retains exactly the keys `format_data.load_train_test` expects |
| `condition_mouse.py` | one-step dt025/60x80 -> dt050/30x40 conditioning |
| `make_dt050.py` | rebins 25 -> 50 ms: spikes summed, video and behaviour averaged |
| `make_fmavg.py` | reconstructs `FM_MovAvg_dt025.npy`, a normalisation file the loader reads but the public release omits |
| `make_shiftfile.py` | re-exports the shifter-corrected worldcam through the authors' own loader so indexing matches |
| `glm_raw_cc.py` | recomputes the unsmoothed single-neuron correlation for a like-for-like comparison with the twin; gated on reproducing the stored smoothed `cc_test` |

Fitting configuration: `Pytorch_Vis` (`ModRun=1`), visual plus shifter, no positional terms,
`model_dt=0.05`, `crop_input=5`, `nt_glm_lag=1`, `Nepochs=10000`.

Two modifications to `fit_GLM.py` were required because the public data release omits files the
authors' loader expects; both are documented in the manuscript's Methods.
