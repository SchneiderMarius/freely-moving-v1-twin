# v1twin — reproducible pipeline

A digital twin of mouse V1 during free movement: a 3D-CNN visual encoder with dual-LSTM
behavioural modulation and FiLM conditioning, trained on three freely moving mice and then probed
in silico with controlled gratings.

Every stage below names the module that runs it, what it reads and what it writes. Paths come
from `src/config.py` (`cfg`), never hard-coded — see **Configuration** at the end.

**Every stage lives in `src/pipeline/` and is driven from one of three notebooks:**

| notebook | stages |
|---|---|
| `01_training.ipynb` | preprocessing, training, the no-behaviour ablation, cross-mouse, the Figure 1B window |
| `02_grating_replay.ipynb` | clamps, grating replay, tuning / contrast / behaviour-modulation / SF-gain metrics |
| `03_allen_rsa.ipynb` | the ten-stage Allen RSA chain |

Each module exposes its functions and has no side effects on import, so you can run a single stage
from a notebook or execute it directly (`python -m pipeline.train`). Stages marked **[GPU]** need a
CUDA device; everything else runs on a laptop from the contents of `results/`.

---

## Stage 0 — data preparation

| script | reads | writes |
|---|---|---|
| `preprocess.py` | raw session files under `cfg.gdrive_raw` | 10-segment train/test split under `cfg.data_root` |
| `preprocess_units.py` | raw spike/waveform data | per-unit waveform classification (BW vs NW) |

`data/raw/` is read-only. Preprocessing writes only to `cfg.data_root`.

## Stage 1 — model training  **[GPU]**

| script | reads | writes |
|---|---|---|
| `train.py` | segmented data from Stage 0 | checkpoint in `cfg.weights_dir` |

The canonical model is `FoundationFiLMLSTMCombiner_v5`. Determinism is off by default; set
`V1TWIN_DETERMINISTIC=1` to pin cuDNN (see `src/training.py:set_random_seed`). Note that this
alone does **not** give bit-exact reproducibility — see **Reproducibility** below.

## Stage 2 — behavioural clamps and grating replay

| script | reads | writes |
|---|---|---|
| `behavior_clamps.py` | segmented behaviour from Stage 0 | `clamp_values.pkl` (13 behavioural states) |
| `grating_replay.py` | checkpoint + clamp values | `cfg.grating_dir/grating_{mean,time}_<state>.pkl` |

The replay freezes the model, clamps the behavioural inputs to a defined state, and presents
drifting gratings over a grid of orientation x spatial frequency x contrast. The canonical replay
is 72 orientations x 12 spatial frequencies x 8 contrasts.

`behavior_clamps.py` re-verifies every field against the existing clamp file on each run and
never overwrites it without `--install`.

## Stage 3 — tuning metrics

| script | reads | writes |
|---|---|---|
| `compute_tuning.py` | grating replay | `cfg.tuning_dir/tuning_all_states.pkl` — per-neuron OSI, DSI, preferred orientation, DoG spatial-frequency fits, F1/F0 |
| `compute_crf_logc.py` | grating replay | contrast-response fits on a log-contrast axis |
| `behavior_modulation.py` | grating replay | `behavioral_tuning_metrics.pkl` |
| `behav_occupancy.py` | segmented behaviour + clamp values | behavioural occupancy: how much real data supports each clamp |
| `pupil_speed_covariation.py` | segmented behaviour | `covariation_speed_pupil.json` |
| `sf_gain_metrics.py` | matched-clamp replays | Figure 4 panels H, I and J as one metric family |
| `seed_gain_vs_sf.py` | replays of several trained models | `multiseed/multiseed_gain_vs_sf.json` |
| `seed_hij_metrics.py` | replays of several trained models | `hij_published.json`, `hij_ext.json` |

## Stage 4 — Allen Institute generalization (RSA)

Runs in a separate conda environment (`allen_env`) because the Allen SDK pins older dependencies.

| script | reads | writes |
|---|---|---|
| `allen_extract.py` | Allen Neuropixels cache | extracted spike/stimulus tables |
| `allen_extract_frames.py` | Allen NWB files | `allen_extracted_data/natural_movie_one_frames.npy` |
| `allen_extract_pertrial.py` | Allen cache | per-trial responses under `cfg.allen_dir/pertrial` |
| `allen_rsa.py` | extracted data + model | representational dissimilarity matrices |
| `allen_cross_mouse_rsa.py` | as above | mouse-to-mouse RSA reference |
| `allen_reliability_filter.py` | per-trial responses | `fig5_reliability_filter.json` — split-half reliability; defines the unit and session set |
| `allen_noise_matched.py` | RDMs | `noise_matched_pseudomouse.json` |
| `allen_equivalence.py` | RDMs + reliability filter | `fig5_final.json` — TOST equivalence test |
| `allen_noisematch_validation.py` | RDMs | `fig5_noisematch_validation.json` — a gate; must return `AGREE` |
| `allen_final_panel.py` | validation + per-trial data | final Figure 5 panel values |

`allen_final_panel.py` refuses to run unless `allen_noisematch_validation.py` returned `AGREE`.
The chain order is not alphabetical; see **Where the Allen stages live, in order** below.

## Stage 4b — GLM comparison baseline

The Figure 5 GLM is the published visual-input GLM of Parker et al. (2022), fit with the authors'
own implementation (`https://github.com/nielllab/pytorchGLM`). The scripts in
`src/pipeline/glm_prepare/` are not modules of this package: they run inside a checkout of that
repository and condition the public Dryad release into the format it expects. See
`src/pipeline/glm_prepare/README.md`.

## Stage 5 — cross-mouse generalization  **[GPU]**

| script | reads | writes |
|---|---|---|
| `cross_mouse.py` | canonical checkpoint | `results/weights_generalize/heldout_*` |

## Stage 6 — figures

One notebook per paper figure. Each loads precomputed results, does no analysis, and writes single
panels to `figures/figure_<name>/` (supplementary panels named `panelSI_*`). Every notebook ends with a lint cell
asserting: no function definitions in the notebook body, exactly one `figure_style()` call, no
absolute paths, no inline font sizes, no hard-coded figure sizes, and every panel saved under a
literal name.

| notebook | figure |
|---|---|
| `figure1_model_performance.ipynb` | prediction accuracy, cross-mouse generalization |
| `figure2_cell_types.ipynb` | broad- vs narrow-waveform tuning differences |
| `figure3_behavioral_modulation.ipynb` | behavioural modulation across six variables |
| `figure4_visual_modulation.ipynb` | visual tuning under behavioural state |
| `figure4_SI_seed_stability.ipynb` | SI: the locomotion effect across retrained models |
| `figure5_allen_rsa.ipynb` | Allen RSA generalization |

All styling lives in `src/plot_utils.py` — colours, panel sizes, fonts and every reused panel
type. Notebooks never set `rcParams` and never define plotting functions.

---

## Configuration

`src/config.py` detects the machine by hostname and sets `data_root`, `weights_dir`,
`results_dir` and `gdrive_raw`. Any of them can be overridden without editing the file:

```bash
export V1TWIN_DATA_ROOT=/path/to/Niell_dataset
export V1TWIN_RESULTS_DIR=/path/to/results
export V1TWIN_WEIGHTS_DIR=/path/to/weights
export V1TWIN_GDRIVE_RAW=/path/to/raw
```

Add your own hostname to `MACHINE_CONFIGS` for a permanent entry.

## Reproducibility

Seeding fixes the random number stream, not the arithmetic. On GPU, parallel reductions combine
floating-point values in a non-deterministic order, and training amplifies those differences, so
two runs with the same seed can end at measurably different models. `V1TWIN_DETERMINISTIC=1` pins
cuDNN's kernel choice, which removes the largest source but not all of them: bit-exact
reproducibility would additionally need `torch.use_deterministic_algorithms(True)` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, neither of which is set here.

## Reference documents

- `METHODS.md` — how each panel was computed, traced back to source
- `README.md` — setup, data availability, and a note on reproducibility


---

## Where the Allen stages live, in order

The Allen chain is ordered and each stage depends on the previous one:

1. `allen_extract` — session responses and metadata
2. `allen_extract_frames` — the natural movie frames
3. `allen_extract_pertrial` — per-trial counts, needed for reliability
4. `allen_rsa` — twin predictions, untrained baseline, RDMs
5. `allen_cross_mouse_rsa` — the mouse-to-mouse reference
6. `allen_reliability_filter` — split-half reliability; defines the unit and session set
7. `allen_noise_matched` — Poisson-resamples the twin at each session's repeat count
8. `allen_equivalence` — TOST equivalence test
9. `allen_noisematch_validation` — **gate**: must return `AGREE`
10. `allen_final_panel` — refuses to run unless stage 9 agreed; writes the Figure 5 values
