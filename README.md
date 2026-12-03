[![license](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

# A digital twin of freely moving mouse V1 learns a general visual code bridging classical physiology and active vision

Please cite as:

> M Schneider, Y Hou, CM Niell, M Beyeler (2026). A digital twin of freely moving mouse V1 learns
> a general visual code bridging classical physiology and active vision.

A 3D-CNN visual encoder with a dual-LSTM behavioral pathway and FiLM conditioning is trained to
predict V1 spiking in freely moving mice from retinocentric video together with locomotion, pupil,
and eye and head movements, then frozen and probed *in silico* under controlled conditions.

## Data

The freely moving recordings are from
[Parker et al. (2022)](https://doi.org/10.1016/j.neuron.2022.08.029) and are available at
[Dryad](https://doi.org/10.5061/dryad.sf7m0cg92) (`ModelData_all.h5`). The head-fixed comparison
dataset is the Allen Brain Observatory Neuropixels release, downloaded automatically through the
AllenSDK.

The trained model weights are included in `data/weights_behave/`, so the grating replay and the
figures can be reproduced without retraining. Only `01_training.ipynb` needs the recordings
themselves.

## Install

```bash
conda env create -f environment.yml
conda activate v1twin
```

`src/config.py` resolves all paths through the `cfg` singleton and points at `data/` by default.
To use data elsewhere, set `V1TWIN_DATA_ROOT`, `V1TWIN_RESULTS_DIR` and `V1TWIN_WEIGHTS_DIR`, or
add an entry for your hostname to `MACHINE_CONFIGS`.

## Notebooks

The pipeline is three notebooks, then one notebook per figure. Figure notebooks load precomputed
results and do no analysis.

* `01_training.ipynb` — preprocessing, model training, the no-behavior ablation, and cross-mouse
  generalization.
* `02_grating_replay.ipynb` — behavioral clamps, the drifting-grating replay, and the tuning and
  behavioral modulation metrics.
* `03_allen_rsa.ipynb` — the representational similarity analysis against the Allen Brain
  Observatory, including the reliability filter and the noise-matched control.
* `figure1_model_performance.ipynb` — Figure 1, prediction accuracy and cross-mouse transfer.
* `figure2_cell_types.ipynb` — Figure 2, orientation, spatial frequency and contrast tuning by
  putative cell type.
* `figure3_behavioral_modulation.ipynb` — Figure 3, behavioral modulation of V1 responses.
* `figure4_visual_modulation.ipynb` — Figure 4, how locomotion and pupil dilation reshape visual
  tuning.
* `figure4_SI_seed_stability.ipynb` — Figure 4 supplement, the same effects across training seeds.
* `figure5_allen_rsa.ipynb` — Figure 5, representational geometry against the head-fixed dataset.

`src/pipeline/` holds each stage as a module. `PIPELINE.md` lists what every stage reads and
writes; `METHODS.md` documents how each panel was computed.

License: [MIT](LICENSE). The bundled Source Sans 3 fonts in `assets/fonts/` are under the SIL Open
Font License 1.1.
