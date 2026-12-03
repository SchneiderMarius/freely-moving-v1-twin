# Methods

Growing implementation record for the paper figures. One section per finalized
figure. Each method documented once under "Shared methods" and referenced by name
from per-panel entries. Tags follow the methods-writeup skill:

- `[SRC <file>:<lines>]` — implementation lives in a `src/` module or pipeline script
- `[INLINE-NOTEBOOK <notebook> cell N]` — implementation lives inline in the figure notebook (also a refactor candidate)
- `[UNRESOLVED: …]` — something the trace could not pin to a concrete value/source
- `[PRODUCER NOT FOUND ON THIS MACHINE]` — a results file is loaded but no script in this snapshot produces it
- `[PARAM DIFF]` — same method, different parameter values across uses (usually intentional; listed for the eye, not flagged as a bug)
- `[INCONSISTENCY]` — divergent implementation of what should be the same operation (loud flag; documented but not silently reconciled)
- `[HISTORY]` — code that doesn't match the producer of the .pkl currently on disk (revision drift)
- `[NEEDS HUMAN]` — a methodological choice that must be *justified* by the author, not just recorded

Citations recorded next to implementations are documentation of intent only —
implementation match against literature is NOT verified here.

---

## Shared methods

### Behavioural input routing in the canonical model
**What it is.** How the six behavioural variables reach the network. This underlies every clamped-replay method below, so it is documented once here.

**Two separate paths, from two separate dataloader tensors** `[SRC src/dataloader.py:107-120]`. The canonical variable order is `behav_key_list = ["speed", "pitch", "roll", "phi", "th", "eyerad"]`.
- **Shifter path** (`behav` argument): `ind_vision = [4, 3, 1, 2]` → `(th, phi, pitch, roll)`, reordered, feeding the shifter MLP `[SRC src/utils/modules.py:15-43]` that corrects the visual input for eye/head position. Four variables only; speed and pupil never reach it.
- **State path** (`behave_state` argument): under the canonical `BEHAV_MODE = "orig_all_behave"`, all six variables in the order above, passed through **unpermuted** `[SRC src/dataloader.py:171]`. `ind_state = [0, 5]` exists in the file but is **not used** in this mode.

Head and eye pose therefore appear on *both* paths, in different column orders. Behavioural ablations (`V1TWIN_STATE_MODE`) act only on the state path; the shifter is deliberately left intact `[SRC src/dataloader.py:210-217]`.

**The state path splits again, positionally, for the dual LSTM** `[SRC src/models/FoundationFiLMLSTMCombiner_v5.py:265, 318-319]`:
```python
arousal_seq = behave_state[..., :2]   # -> "arousal" LSTM
pose_seq    = behave_state[..., 2:]   # -> "pose" LSTM
```
Because the column order is `[speed, pitch, roll, phi, th, eyerad]`, the split is by position and **the group names do not match their contents**:

| LSTM | name suggests | actually receives |
|---|---|---|
| "arousal" | speed, pupil | **speed, head pitch** |
| "pose" | pitch, roll, phi, th | **roll, phi, th, pupil** |

Pitch is a head-pose variable and pupil is an arousal variable, so both sit in the opposite group. The grouping is *arbitrary* rather than incorrect — no downstream computation depends on the names, and the model is valid as trained — but it is not the grouping the code comments described, and the canonical model was **not** retrained over it (discovered 2026-09-22; comments corrected, weights untouched). Any methods text must state the true grouping. The same positional split is in `[SRC src/models/FoundationLSTMCombiner_v1.py:119-120]`.

Worth noting when reading the behavioural-gain analyses: **speed and head pitch share an LSTM**, and pitch is the variable that most often competes with locomotion for the high-spatial-frequency gain effect.

**The FiLM path has no such grouping.** `SplitBehaviorNonLocal3D` `[SRC src/models/FoundationFiLMLSTMCombiner_v5.py:41-131]` — where "Split" refers to separate *spatial* and *temporal* attention streams, not to a behaviour split — conditions on the time-averaged full behaviour vector through five `nn.Linear(behav_dim, ·)` layers (`film_theta_t`, `film_phi_t`, `film_theta_s`, `film_phi_s`, `beta`). All variables feed every FiLM layer; any mixing is learned.

### Behavioral grid response sampling
**What it computes.** For each (behavior, z-score step, mouse) triple, a per-neuron mean firing-rate prediction from the trained digital-twin model under a coarse drifting-grating visual ensemble, with all *non-swept* behavioral variables clamped to neutral. Produces the dense ΔFR-vs-z curves that drive Figure 3's overlays and the modulation indices in the histogram sub-panels.

**Implementation.** `[SRC grating_replay.py:763-882 run_behavior_grid]` (function body). Output saved as `results/<ARCH>/grating_replay/behavior_grid_results.pkl` with structure `{'results': {bvar: {z_val: {file_id: mean_response[N]}}}, 'z_steps': [...], 'behav_keys': [...], 'coarse_visual': {oris, sfs, contrast}}`.

**Parameters (traced to concrete values).**
- **z-step grid (11 values):** `[-2.0, -1.5, -1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0, 1.5, 2.0]` `[SRC grating_replay.py:794]`
- **Behavioral variables swept (6):** `['speed','eyerad','pitch','roll','phi','th']` — from `clamp_values.pkl['behav_keys'][:cfg.BEHAV_DIM]` where `cfg.BEHAV_DIM = 6` `[SRC grating_replay.py:786, src/config.py:116]`
- **Coarse visual grid (36 conditions):**
  - Orientations: `range(0, 360, 30)` = 12 oris `[SRC grating_replay.py:789]`
  - Spatial-frequency indices `[3, 8, 20]` into `cfg.SPATIAL_FREQS = [0,1,2,3,4,6,8,12,16,20,24,32]` → SFs of 3, 16, 24 (cycles/image) `[SRC grating_replay.py:790, src/config.py:148]`
  - Contrast: `CONTRASTS[5]` = 0.714 (single moderate level) `[SRC grating_replay.py:791]`
  - Temporal frequency: `cfg.TEMPORAL_FREQ` = 2 Hz `[SRC src/config.py:149]`
  - Grating frames: 30 (function default; differs from `cfg.GRATING_FRAMES = 35` used by `run_visual_grid`) `[SRC grating_replay.py:764, src/config.py:151]` — `[PARAM DIFF]` between modes, intentional per the docstring distinction "MODE 2 — Dense behavior grid x coarse visual grid"
  - Bin width: `cfg.DT` = 0.048 s `[SRC src/config.py:152]`
- **Clamp protocol per (bvar, z_val) cell** `[SRC grating_replay.py:828-837]`:
  - Build a 6-dim z-score vector, all entries = 0
  - For non-speed sweeps, set speed to z corresponding to 0 cm/s (stationary) using `zscore_stats['speed']` mean/std from `clamp_values.pkl` `[SRC grating_replay.py:820, 832-834]`
  - Set the swept variable to `z_val`
- **Forward pass** `[SRC grating_replay.py:847-862]`: stack `n_clips = grating_frames - seq_len + 1` sliding-window clips of `seq_len = cfg.SEQ_LEN = 5` frames; sub-batch at 256; collect predictions; average over grating-only clips.
- **Aggregation** `[SRC grating_replay.py:866-870]`: per (bvar, z, file_id), average per-clip means across all 36 visual conditions → single response vector of length N (neurons in that mouse).
- **Trained model loaded:** `FoundationFiLMLSTMCombiner_v5` weights from `cfg.weight_stem(...)`, picked by `load_model_for_replay` (called at L1037). Per `cfg.weight_stem` defaults: `l1=1, behave_dim=6, norm='zscore'` `[SRC src/config.py:201-207]`.

**Inputs.**
- `clamp_values.pkl` from `cfg.behav_dist_dir / "clamp_values.pkl"` `[SRC grating_replay.py:782]`
- Trained-model checkpoint from `cfg.weights_dir / f"{stem}_val.pth"` (loaded by `load_model_for_replay`)

**Flags.**
- `[PRODUCER NOT FOUND ON THIS MACHINE]` — `clamp_values.pkl` is loaded but no script in this repo (Mac or Ubuntu REF snapshot) produces it. Cross-ref the README's Data section §1: the clamp data ultimately derives from the behavioral distributions of the Niell freely-moving recordings (`cfg.gdrive_raw` 16ms H5 files), but the specific script that wrote `clamp_values.pkl` is not in either snapshot. The user notes that "behavioral clamping values were adjusted/changed at some point" — confirming the file is a precomputed artifact whose producer evolved separately.
- `[HISTORY]` — the `behavior_grid_results.pkl` currently on disk was produced by a **prior revision** of `run_behavior_grid`, not the version at `[SRC grating_replay.py:763-882]` as it stands today. The current call site at L1056 (`run_behavior_grid(model, model_args, behav_keys, zscore_stats, device, results_dir=_results_dir)`) passes 5 positional args + `results_dir=` keyword, which would bind `device ← behav_keys` and trigger a `TypeError` for duplicate `results_dir`. The function body (which uses the bound `device` for tensor operations) is internally consistent with an *older* signature like `(model, model_args, behav_keys, zscore_stats, device, ...)`. The Ubuntu REF copy carries the **same** signature/caller mismatch (the project record lists `grating_replay.py` as DIVERGENT but the divergence is small; both copies are post-refactor). The methodology described above is taken from the function body's intent + the docstring, both of which are unambiguous; the call-site bug is a separate fix-up that does not affect the existing .pkl content.

**Reused by.** All Figure 3 panels (every `panel_beh_{bv}`, every `panel_beh_{bv}_pctchange`, `figure3_main`).

---

### Hz conversion
**What it computes.** Convert raw model-output per-bin spike-count predictions (units: counts per `cfg.DT` = 48 ms bin) to firing rate in Hz.

**Implementation.** Two equivalent forms exist in the codebase:
- `arr / DT` — i.e. divide by 0.048 = multiply by ≈20.83 `[SRC figure_behavior_modulation.py:130]` (in the legacy metrics-producer script, applied at .pkl assembly time)
- `R_BEH * (1000.0 / 48.0)` — same multiplicative factor 1000/48 ≈ 20.833, applied conditionally `if R_BEH.max() < 10:` as a heuristic guard `[INLINE-NOTEBOOK figure3_behavioral_modulation.ipynb cell 2 L17-20]`

The two forms are mathematically identical (1/0.048 = 1000/48); the notebook's guard exists because the .pkl could in principle already be in Hz if the producer pre-converted. `[PARAM DIFF / no-op]` — surfaced for the eye, not a bug.

**Reused by.** All Figure 3 panels (every overlay reads `R_BEH_HZ`).

---

### Modulation Index (MI)
**What it computes.** Per-neuron, per-behavior scalar in `[-1, +1]` summarizing the response asymmetry across the swept-z extremes.

**Formula.**
```
MI[bv, n] = ( R(z=+2)[bv, n] - R(z=-2)[bv, n] )
          / ( |R(z=+2)[bv, n]| + |R(z=-2)[bv, n]| + 1e-6 )
```
The `1e-6` epsilon stabilizes near-zero baselines; without it, neurons with both endpoints near zero would have unbounded MI.

The z-extremes come from `argmin(|z_steps - 2.0|)` and `argmin(|z_steps + 2.0|)`, which on the 11-step grid resolve to the literal endpoints `z_steps[10] = +2.0` and `z_steps[0] = -2.0` `[INLINE-NOTEBOOK figure3_behavioral_modulation.ipynb cell 2 L23-26]`.

**Citation (intent only).** Matches the symmetric-difference-over-symmetric-sum form widely used for state-modulation indices in mouse V1 (e.g. running modulation, pupil modulation). Literature match NOT verified here per skill protocol.

**Reused by.** MI histogram sub-panel of every Figure 3 panel.

---

### Population mean ± SEM overlay
**Procedure (per behavior, per overlay variant).**
```
c    = curves[ np.isfinite(curves).all(axis=1) ]     # drop neurons with any non-finite trace
mean = np.nanmean(c, axis=0)
SEM  = np.nanstd(c, axis=0) / sqrt(c.shape[0])
ax.fill_between(z_steps, mean - SEM, mean + SEM, alpha=0.25)
```
`[INLINE-NOTEBOOK figure3_behavioral_modulation.ipynb cells 3 (canonical), 4 (pctchange), 5 (composite)]`

**Note.** Identical code is duplicated across cells 3, 4, 5 with one input change (`R_meansub_hz` vs `R_pctchange`) — `NOTEBOOK_AUDIT.md §5` flagged this as the strongest extraction candidate.

**Reused by.** Every overlay sub-panel.

---

### Mean-subtracted ΔFR (canonical overlay variant)
**Per-neuron computation.**
```
R_meansub_hz[bv, :, n] = R_BEH_HZ[bv, :, n] - mean( R_BEH_HZ[bv, :, n] over z )
```
i.e. subtract each neuron's mean firing rate across the 11 z-steps to center curves on zero ΔFR.

**Y-axis bounds (data-driven, shared across the 6 canonical panels).**
- `OV_YLO = 5th percentile - 0.08 × (95th - 5th)`
- `OV_YHI = 95th percentile + 0.08 × (95th - 5th)`
Pooled over all neurons, behaviors, z-steps. `[INLINE-NOTEBOOK figure3_behavioral_modulation.ipynb cell 2 L39-45]`

**Population display (overlay):** per-neuron traces (`alpha=0.05, lw=0.4, rasterized`) + Population mean ± SEM (see shared method above).

**Reused by.** All 6 `panel_beh_{bv}.{pdf,jpg}` + `figure3_main` composite.

---

### Percent-change ΔFR (pctchange overlay variant)
**Per-neuron computation.**
```
R_pctchange[bv, :, n] = clip(
    ( R_BEH_HZ[bv, :, n] - mean(R_BEH_HZ[bv, :, n] over z) )
    / ( mean(R_BEH_HZ[bv, :, n] over z) + EPS_PCT )
    * 100,
    -PCT_CLIP, PCT_CLIP
)
```

**Parameters (cell-1 constants).**
- `EPS_PCT = 1e-3` — denominator stabilizer for near-zero per-neuron means `[INLINE-NOTEBOOK figure3_behavioral_modulation.ipynb cell 1 L30]`
- `PCT_CLIP = 200` — hard ±% clip to bound runaway ratios `[INLINE-NOTEBOOK cell 1 L29]`

**Y-axis bounds.** Ticks at `[-15, 0, 15]%`; bounds at `±17.7%` (×1.18 padding from outermost tick) `[INLINE-NOTEBOOK cell 1 L31, cell 2 L51]`.

**Reused by.** All 6 `panel_beh_{bv}_pctchange.{pdf,jpg}`.

---

### MI histogram (horizontal bar, right sub-panel)
**What it draws.** Horizontal histogram of `MI[bv]` across all N neurons, with a median tick.

**Parameters.**
- Bins: 30 `[INLINE-NOTEBOOK figure3_behavioral_modulation.ipynb cell 1 L15 (MI_N_BINS)]`
- Symmetric range: `MI_SYM_LIM = min(1.0, max(|p1|, |p99|) + 0.02)` pooled over all 6 behaviors `[INLINE-NOTEBOOK cell 2 L27-30]`
- Shared `MI_XMAX` (peak bin count across the 6 behaviors) sets the bar-axis range so visual comparisons are calibrated
- Bar styling: `color = BEHAV_COLORS[bv]` from `src.plot_utils`; `alpha = 0.78` `[INLINE-NOTEBOOK cell 1 L20-21]`
- Median tick: black horizontal line at y=median, length = `MI_XMAX × 0.35` `[INLINE-NOTEBOOK cell 1 L24, cells 3-5]`
- Pre-binning step: clip MI values to `[-MI_SYM_LIM, +MI_SYM_LIM]` so the outermost bins capture saturated neurons rather than being undercounted.

**Reused by.** Right sub-panel of every Figure 3 panel.

---

### Good-neuron inclusion mask (`load_neuron_mask`)
**What it computes.** A boolean per-neuron mask of well-predicted neurons, from the model's held-out
prediction quality.

**Implementation.** `[SRC src/plot_utils.py:309-356]`. Reads per-neuron smoothed Pearson r
(`correlation_smooth`, 41-frame kernel) from the training summary pkl (`cfg.summary_path()`), pooled
over `cfg.FILE_IDS`; mask = `r ≥ cfg.NEURON_INCLUSION_R_SMOOTH`.

**Parameters.** `cfg.NEURON_INCLUSION_R_SMOOTH = 0.15` `[SRC src/config.py]`. Yields **222 / 223**
good neurons.

**Reused by.** Every Figure 4 scatter/violin panel (population base). Not used by Figure 3 (which
filters at the behavioral-grid level, not by r). Expected to be shared with the SI tuning figures.

---

### Grating onset exclusion (`[5:]`)
**What it computes.** Drops the blank-warm-up portion of each grating clip train before averaging to
a per-condition response.

**Implementation.** `GRAT_CLIP_START = 5 = BLANK_FRAMES = seq_len`: the first 5 sliding-window clips
contain blank frames, so the per-condition response is the mean over clips ≥ 5
(`grating_time[5:].mean(axis=0)`). Applied in the producer when building the metric tensor
`[SRC compute_tuning.py:46, 226, 250]` and again in the notebook when reconstructing `R` from the
raw `grating_time_{state}.pkl` `[INLINE-NOTEBOOK figure4_visual_modulation.ipynb cell 1]`.

**Parameters.** `seq_len = 5` `[SRC grating_replay.py:395]`.

**Reused by.** Figure 4 response-tensor reconstruction + the per-state tuning metrics. Distinct from
Figure 3's behavioral-grid clip averaging.

---

### Per-state tuning metrics (`tuning_all_states.pkl`)
**What it computes.** Per-neuron visual-tuning scalars, computed independently per behavioral state,
that Figure 4 contrasts between states.

**Implementation / producer chain.** `grating_replay.py` (per-state grating replay) →
`results/<ARCH>/grating_replay/grating_time_{state}.pkl` → `compute_tuning.py` →
`results/<ARCH>/tuning_stationary/tuning_all_states.pkl`. For each state the producer builds
`R[n_ori, n_sf, n_c, N]` from the onset-excluded mean (see "Grating onset exclusion") and stores:
- **FR** (`fr_mean`): mean evoked rate over all non-zero SFs × all orientations at **max contrast**
  `[SRC compute_tuning.py:134]`.
- **OSI** (`osi_po`): `(R_pref − R_orth)/(R_pref + R_orth + 1e-10)`, orth = pref + 90°, on the
  orientation tuning at each neuron's best SF averaged over the **top-2 contrasts**
  (`top_k_contrasts = 2`, hard-coded at the call site) `[SRC compute_tuning.py:52-66, 90-98, 137-138]`.
- **Preferred orientation** (`pref_ori_continuous`): vector-mean double-angle
  `rad2deg(angle(Σ exp(2iθ)·R)/2) mod 180`, range [0,180)° `[SRC compute_tuning.py:283]`.
- **SF preference / bandwidth** (DoG fit): `fit_sf_dog` difference-of-Gaussians
  `R(sf)=A_e·exp(−sf²/2σ_e²) − A_i·exp(−sf²/2σ_i²) + B`; `sf_pref` = argmax of the fitted curve,
  bandwidth = FWHM in octaves. `sf_pref`/`sf_bw` fit at the neuron's preferred orientation;
  **`sf_bw_allori`** (the version Figure 4 uses) fit on the SF curve **averaged over all 72
  orientations** at max contrast `[SRC src/analysis_tuning.py:181; compute_tuning.py:163, 260-270]`.
- **SF-fit flags**: `sf_ok` (DoG fit succeeded), `sf_is_lp` (DoG peak at lowest tested SF), `lp_ratio`
  = SF0-response / best-non-zero-SF response `[SRC compute_tuning.py:163-169, 278]`.

**Parameters / units.** SF stored in cycles/image; notebook converts to cpd with `CPD_SCALE = 1/120`
`[INLINE-NOTEBOOK cell 0]`. `DT = cfg.DT = 0.048 s` (rate scaling, PSTH axis). Citation in code:
Niell & Stryker 2008, Hawken & Parker 1987 `[src/analysis_tuning.py:168]` — match NOT verified here.

**Flags.** `[HISTORY-RESOLVED]` `tuning_all_states.pkl` was **regenerated 2026-05-28** against current
data with `cfg.LP_THRESHOLD = 0.65`; the earlier stored-vintage drift documented in
`archive/exploratory/figure_4/METRIC_IMPLEMENTATIONS.md` (deterministic OSI reproduced at r = 0.74)
no longer applies to the regenerated file. See MAINTENANCE.md.

**Reused by.** All Figure 4 metric panels. Shared with the SI tuning figures; not used by Figure 3.

---

### Bandpass-neuron filter (`cfg.LP_THRESHOLD`)
**What it computes.** The neuron subset entering SF-bandwidth / SF-preference / gain analyses —
neurons with a genuine non-low-pass spatial-frequency tuning.

**Implementation.** `bandpass = good & sf_ok & ~sf_is_lp & (lp_ratio < cfg.LP_THRESHOLD)`, defined
**from the baseline state** (`speed_stationary`) and applied uniformly to both contrasted states
`[INLINE-NOTEBOOK figure4_visual_modulation.ipynb cell 1]`.

**Parameters.** `cfg.LP_THRESHOLD = 0.65` `[SRC src/config.py]`. Yields **157** neurons. The historical
0.5 / 0.65 / 0.7 threshold drift across older files was canonicalized to `cfg.LP_THRESHOLD = 0.65` on
2026-05-28; all live files now read cfg.

**Reused by.** Figure 4 SF-BW / SF-pref / gain / pupil-SF-pref panels. Shared with an earlier implementation (figure_2.py, not included) and
the SI SF figures.

---

### Two-state paired scatter (`plot_state_scatter_ax`)
**What it draws.** Baseline (x) vs comparison-state (y) per-neuron scatter with a dashed unity
diagonal, equal x/y limits at the 99th percentile, grey dots.

**Implementation.** `[SRC src/plot_utils.py:668]`. Returns `(p, Δ)` with `Δ = y − x` over finite pairs
and `p` = paired **Wilcoxon signed-rank** (computed when n ≥ 10). All fonts 7 pt.

**Reused by.** panel_fr_scatter, panel_osi_scatter, panel_sfbw_scatter, panel_sfpref_scatter; pupil
panel_pupil_fr/osi/sfpref_scatter; composite.

---

### Preferred-orientation stability scatter (`plot_preferred_orientation_scatter_ax`)
**What it draws / computes.** Takes raw `pref_ori_continuous` arrays and wraps internally to a signed
circular shift `Δ = ((θ_comp − θ_base + 90) % 180) − 90` (orientations mod 180°, Δ ∈ [−90,90)). Plots
y = θ_base + Δ vs x = θ_base, so deviation from unity = the wrapped shift (e.g. (175°,5°) reads as
+10°, not −170°).

**Implementation.** `[SRC src/plot_utils.py:720]`. Returns `(p, Δ_wrapped)`, p = Wilcoxon signed-rank of
Δ vs 0; the wrap matches the Figure-4 survey `[SRC archive/exploratory/figure_4/.../survey_core.py:63]`.
Panel titles report median |Δ| and % within 30°.

**Reused by.** panel_pref_orientation_scatter, panel_pupil_pref_orientation_scatter (and their `_delta`
companions, which histogram the returned Δ).

---

### Companion Δ histogram (`plot_delta_marginal`)
**What it draws.** Histogram of the paired differences returned by the scatter methods, with x-limits
**symmetric** about ref = 0 and **mirror-image ticks** (drops cleanly into a scatter corner), annotated
with `p_to_stars(p)` of the parent test.

**Implementation.** `[SRC src/plot_utils.py:820]`.

**Reused by.** All six `_delta` panels (FR, OSI, SF-BW, SF-pref, pref-ori — locomotion; FR, OSI,
SF-pref, pref-ori — pupil).

---

### Two-state tuning / PSTH curve (`plot_two_state_tuning_curve`)
**What it draws.** Two overlaid state curves (stationary/running or P10/P90 colors), optional SEM
bands; `log_x` for SF axes, `onset_line` for the PSTH onset marker.

**Implementation.** `[SRC src/plot_utils.py:772]`.

**Reused by.** panel_psth_example, panel_orientation_example, panel_sf_tuning_example.

---

### Multi-group gain violin (`plot_gain_violin_ax`)
**What it draws.** Per-group violins with optional significance brackets (`p_pairs`).

**Implementation.** `[SRC src/plot_utils.py:953]`.

**Reused by.** panel_gain_by_pref_sf, panel_gain_by_stim_sf, composite.

---

### FR gain and per-SF gain zones (inline)
**What it computes.** Whole-neuron FR gain `fr_gain = fr_run / (fr_stat + 1e-4)`; and per-SF gain along
the baseline preferred-orientation SF curve `g(sf) = R_run / (R_stat + 1e-4)`, averaged within three
zones relative to the neuron's baseline `sf_pref` — **below** (sf < 0.5×), **at** ([0.5×, 2×]),
**above** (sf > 2×). Computed for bandpass neurons only.

**Implementation.** `[INLINE-NOTEBOOK figure4_visual_modulation.ipynb cell 1]`. Mirrors the retired
legacy composite builder (`archive/figures/figure4_visual_modulation_composite_legacy.py`); now inline
— **refactor-into-`src/` candidate**.

**Reused by.** panel_gain_by_pref_sf, panel_gain_by_stim_sf, panel_gain_vs_bw.

---

### Significance stars (`p_to_stars`)
`**** < 1e-4`, `*** < 1e-3`, `** < 1e-2`, `* < 5e-2`, else `ns`. `[SRC src/plot_utils.py:269]`.
Single project-wide convention. Reused by: every panel that prints stars (Fig 3 and Fig 4).

---

### Panel save (`save_panel`)
Writes each panel as **PDF + JPG**, dpi = 300, `bbox_inches=None` (preserves the cm figsize for
Illustrator). `[SRC src/plot_utils.py:278]`. Reused by: every panel (Fig 3 and Fig 4).

---

### Paired Cohen's d
`d = mean(Δ) / std(Δ, ddof=1)` on the paired within-neuron difference, computed inside the metric's
neuron filter. `[INLINE-NOTEBOOK figure4_visual_modulation.ipynb cell panel_locomotion_vs_pupil_d]`.
Reused by: panel_locomotion_vs_pupil_d.

---

### Cell-type (BW/NW) waveform classification
**What it provides.** A per-neuron, state-independent excitatory/inhibitory label used to split the
population into broad-waveform (**BW**, putative excitatory pyramidal) and narrow-waveform (**NW**,
putative inhibitory parvalbumin interneuron) cells.

**Implementation.** `cell_type` field of `tuning_all_states.pkl` = per-mouse concatenation of
`ui["exh_inh"]` `[SRC compute_tuning.py:381-385, 428]`, where `exh_inh` is a **spike-waveform-width**
classification (broad = 1 = BW; narrow = 0 = NW) extracted upstream in `preprocess_units.py`. One
label per neuron, not recomputed per state. Masks: `bw = (cell_type==1) & good`,
`nw = (cell_type==0) & good` (good from the inclusion mask above) → **N = 150 BW / 72 NW**.

**For the methods prose.** "Broad-waveform (BW) cells, putative excitatory pyramidal neurons;
narrow-waveform (NW) cells, putative inhibitory parvalbumin interneurons; classification from spike
waveform width upstream of this analysis pipeline." The panel-A waveform illustration is generated from
waveform data stored upstream (off-repo) and composited in Illustrator — **not** produced by the figure
notebook. Implementation match to literature NOT verified here.
Reused by: all Figure 2 panels.

### Unpaired mirrored histogram (`plot_mirrored_hist`)
Axes-level Kerlin-style mirrored histogram of two **unpaired** populations (top up, bottom down),
normalised to **percent of each population** (`pct=True`) so unequal n (150 BW vs 72 NW) are comparable.
Optional **low-pass categorical bar** (`lp_top`/`lp_bottom`) drawn one bin past the data range with an
axis-break "//" and an `'L.P.'` tick; solid **mean** / dashed **median** lines per population;
significance via **Mann-Whitney U** (`stat_test='mwu'`), stars optional (`show_stars`). Returns the
p-value. `[SRC src/plot_utils.py:534]` Rewritten 2026-05-28 from the legacy figure-level version
(which built its own figure, had no LP bar / mean line / stat). Distinct from `plot_delta_marginal`
(paired Δ). Reused by: the five Figure 2 histogram panels + composite.

### Unpaired two-population violin (`plot_violin_pair_ax`)
Axes-level two-violin comparison (e.g. BW vs NW). Default test **Mann-Whitney U** (optional
`stat_test='perm'` → two-sample permutation `perm_test_mean_diff`); optional mean ticks + significance
bar (`show_stars`). Returns the p-value. `[SRC src/plot_utils.py:620]` Rewritten 2026-05-28 from the
figure-level `plot_violin_exc_inh` (which built its own figure and used the permutation test by default).
Reused by: the five Figure 2 violin panels + composite.

### p-value title label (`p_to_label`)
Compact "p + stars" string for panel titles: `'p<0.0001 ****'`, `'p=0.003 **'`, or `'ns'`.
`[SRC src/plot_utils.py:278]` Single-source companion to `p_to_stars`; keeps one p-formatting
convention. Reused by: all Figure 2 histogram/violin panel titles.

---

### Correlation-distance RDM
**What it computes.** A representational dissimilarity matrix (RDM): the population-response vector at
each (subsampled) movie time bin, compared to every other bin by **correlation distance** (`1 − Pearson r`),
yielding a symmetric `[n_bins × n_bins]` matrix ∈ [0, 2].

**Implementation (producer).** `compute_rdm` orients the response to `[n_bins, n_neurons]`, selects the
subsampled bins, then `squareform(pdist(R_sub, metric='correlation'))` `[SRC allen_rsa.py:347-360]`.
`DISTANCE_METRIC = 'correlation'` `[SRC allen_rsa.py:63]`.

**Bin selection (producer).** `model_bins = arange(N_SKIP_EDGE, n_bins − PREDICT_OFFSET)`,
`allen_bins = model_bins + PREDICT_OFFSET`, then subsample every `TEMPORAL_SUBSAMPLE`-th
(`allen_subsample = allen_bins[arange(0, n_aligned, TEMPORAL_SUBSAMPLE)]`) → **122** bins
`[SRC allen_rsa.py:186-196, 338-343]`. Constants: `N_SKIP_EDGE = 4` (clamped edge frames from
extraction), `PREDICT_OFFSET = 1` (response lags clip by one bin), `TEMPORAL_SUBSAMPLE = 5`
(non-overlapping 5-frame input windows) `[SRC allen_rsa.py:62, 186, 195]`.

**Display mirror (notebook).** `src.analysis_rsa.compute_correlation_rdm` recomputes an RDM for the
panel-B *example* visualization only: mean-center each bin's population vector, L2-normalize, `1 − cosine`
(= `1 − Pearson` = correlation distance), subsampling every 5th to ≤120 bins → **120** bins
`[SRC src/analysis_rsa.py:13-28]`. The distance metric is identical to the producer's; the subsample
(120 vs 122, no edge/offset alignment) differs. `[PARAM DIFF]` — display-only; headline RSA values are
loaded from the producer pkl, never recomputed in the notebook (the module docstring states this).

**Reused by.** Every Figure 5 panel (all RSA values; panel B example RDMs).

---

### RSA (Spearman of RDM upper triangles)
**What it computes.** Representational similarity between two RDMs = Spearman rank correlation between their
**k = 1 upper triangles** (off-diagonal dissimilarities). `[SRC allen_rsa.py:417-423 rsa_correlation]`;
display mirror `[SRC src/analysis_rsa.py:31-35 rsa_correlation]`. Rank-based, so invariant to monotone
rescaling of dissimilarities (this is why the panel-B rank-transformed RDM display is the commensurable one).

**Reused by.** Figure 5 panels C/D/E (twin-vs-Allen, inter-mouse, pixel, untrained RSA).

---

### Twin / untrained / pixel RDMs (Allen natural movie)
**Twin inference.** `FoundationFiLMLSTMCombiner_v5`, checkpoint
`FoundationFiLMLSTMCombiner_v5_l1_1_behave_dim_6_norm_zzscore_val.pth` `[SRC allen_rsa.py:248-255]`.
Forward pass over the Allen natural-movie-one frames resized to 60×80, as sliding-window 5-frame clips
(`MODEL_SEQ_LEN = 5`); **behavioral inputs clamped to zero** (vision-only: `behav_dim_vis = 4`,
`behav_dim_state = 6` tensors of zeros) `[SRC allen_rsa.py:269-301]`. Produces `model_predictions.npz`
= `{file_id: [n_bins=612, N_neurons]}` for the 3 training mice `[SRC allen_rsa.py:306]`.

**Trained-twin RDM = pooled across the 3 mice:** concatenate the 3 mice's predicted responses at the
subsampled bins along the neuron axis (223 neurons total) → one `pdist`-correlation RDM `pooled_model_rdm`
`[SRC allen_rsa.py:382-386]`. `rsa_model_vs_allen[sid] = Spearman(pooled_model_rdm, allen_rdm[sid])`
`[SRC allen_rsa.py:427-430]`.
**Untrained:** identical pipeline with a random-init model (no `load_state_dict`) `[SRC allen_rsa.py:257-259,
388-398, 449-453]`.
**Pixel baseline:** most-recent movie frame per Allen bin (`clip_indices[allen_subsample, 0]`), 60×80 frame
flattened to a pixel vector, `pdist`-correlation RDM `[SRC allen_rsa.py:401-407, 462-465]`.

**Reused by.** Figure 5 panel C (the trained / untrained / pixel groups) and the per-session arrays in D/E.

---

### Noise ceiling — cross-validated vs inclusive (Allen inter-session)
**What it computes.** How well one Allen session's RDM is predicted by the *other* Allen sessions — the
upper bound on any model's achievable RSA.
- **cross-validated (cv):** each session's RDM vs the **leave-one-out mean** of the OTHER sessions' RDMs
  (Spearman), averaged over sessions = 0.509 — the conservative bound and the **canonical "% of noise
  ceiling" denominator** `[SRC allen_rsa.py:476-491, 498]`.
- **inclusive:** each session vs the mean of **all** sessions (incl. self) = 0.555 (inflated)
  `[SRC allen_rsa.py:493-496, 499]`.

**Stored-key semantics `[PARAM DIFF / naming]`.** `allen_rsa_results.pkl["noise_ceiling_upper"] = nc_cv`
(cross-validated; numerically the *lower* value, but the canonical denominator);
`["noise_ceiling_lower"] = nc_inclusive` `[SRC allen_rsa.py:664-665]`. The key names are retained from
an earlier revision where "upper/lower" referred to bound *position*; the inline variables and comments
were renamed to `nc_cv` / `nc_inclusive` to remove the ambiguity (commit e42cbb2). Citation in code:
Nili et al. 2014 — match NOT verified here.

**Reused by.** Figure 5 panel C (noise-ceiling band + 67% NC annotation).

---

### Per-session inter-mouse RSA distribution + Mann-Whitney test
**What it computes.** The Allen mouse-vs-mouse RSA reference distribution, and whether the trained twin
falls inside it. Per session, the same correlation-distance RDM (`allen_bins`, identical constants to the
producer) `[SRC allen_cross_mouse_rsa.py:65-72]`; then **all pairwise** Spearman between session RDMs →
`inter_mouse_rhos` = **325 = C(26,2)** `[SRC allen_cross_mouse_rsa.py:88-99]`. `model_rhos =
list(allen_rsa_results["rsa_model_vs_allen"].values())` (26) `[SRC allen_cross_mouse_rsa.py:111]`.
Headline test: two-sided **Mann-Whitney U** (trained `model_rhos` vs `inter_mouse_rhos`) →
`mw_p_model_vs_inter_mouse` `[SRC allen_cross_mouse_rsa.py:121]`.

**`[HISTORY-RESOLVED]`.** `cross_mouse_rsa.pkl` was **regenerated on the Mac 2026-05-29** over all 26
sessions (single vintage with `allen_rsa_results.pkl`); the prior on-disk pkl (Apr 14 03:17) was a partial
run — 10 sessions / 45 pairs and only 5 `model_rhos` — and its stored MWU p = 0.925 reproduced nothing in
the final data. See MERGE_LOG.md "## Regeneration" and `archive/exploratory/figure_5/EXPLORATION_LOG.md`.

**Reused by.** Figure 5 panel C (inter-mouse group + the ns bracket), panel D (per-session inter-mouse mean).

---

### RSA display plotters (`plot_utils`)
Axes-level, all 7 pt, sparse ticks via `_sparse_ticks` (≤4 nice ticks per continuous axis)
`[SRC src/plot_utils.py:32]`:
- **`plot_response_heatmap_ax`** `[SRC src/plot_utils.py:1153]` — neurons × time-bins, z-scored per row,
  `gaussian_filter1d(sigma=3)` along time, sorted by peak time, `RdBu_r` at ±`vmax` (=3).
- **`plot_rdm_ax`** `[SRC src/plot_utils.py:1200]` — RDM heatmap (`magma`); `rank_transform=True` →
  `_rank_transform_rdm` (off-diagonal dissimilarities → rank scaled to [0, 1], diagonal 0) on a shared
  [0, 1] colorbar `[SRC src/plot_utils.py:1184 _rank_transform_rdm]`. Citation in code: Kriegeskorte
  2008, Nili 2014 (rsatoolbox `rank_transform`) — match NOT verified here.
- **`plot_rsa_swarm_ax`** `[SRC src/plot_utils.py:1223]` — grouped jittered dots (muted: `s=11, alpha=0.3,
  no edge`) + opaque mean±SD marker per group; `noise_ceiling=(cv, inclusive)` shaded band (min→max);
  `nc_percent_group` annotates `mean/cv` as "% NC" (cv = `noise_ceiling[0]`); `sig_pairs` brackets via
  `add_sig_bar`.
- **`plot_rsa_scatter_ax`** `[SRC src/plot_utils.py:1273]` — main + optional control scatter, each with an
  OLS line (`linregress`); annotates the main series' **Spearman ρ** + `p_to_stars`. Returns `(rho, p)`.

**Reused by.** Figure 5 panels B (heatmap, RDM), C (swarm), D + E (scatter).

---

## Figure 3 — Behavioral modulation

Notebook: `figure3_behavioral_modulation.ipynb` (renamed 2026-05-27 from an earlier implementation (06_figure3_final.ipynb, not included)).

Producer chain (top of data flow → notebook):
```
preprocess.py            → preprocessed segments
train.py          → weights_behave/{stem}_*.pth, _summary.pkl
grating_replay.py        → results/<ARCH>/grating_replay/behavior_grid_results.pkl
  --mode behavior             (calls run_behavior_grid; see Shared methods → "Behavioral grid response sampling")
figure3_behavioral_modulation.ipynb
                             → figures/<ARCH>/figure_behavior_modulation/panels/
```

All 13 figure-3 panels share the same data source and the same set of Shared methods, varying only in (a) which behavior `bv` is rendered and (b) which overlay variant (canonical mean-subtracted vs percent-change). Per-panel entries are intentionally terse.

### Panels (canonical: mean-subtracted ΔFR overlay + MI histogram)

For each `bv ∈ {speed, eyerad, pitch, roll, phi, th}`, `panel_beh_{bv}.{pdf,jpg}` shows:

- **Left sub-panel:** overlay using *Mean-subtracted ΔFR* (Shared methods).
- **Right sub-panel:** *MI histogram* (Shared methods).

**Inputs traced (identical for all 6):**
```
results/<ARCH>/grating_replay/behavior_grid_results.pkl
   ← 03_grating_replay.run_behavior_grid  [HISTORY — see Shared methods flag]
        ← cfg params: BEHAV_DIM=6, TEMPORAL_FREQ=2, CONTRASTS, SPATIAL_FREQS,
          GRATING_FRAMES (mode 2 uses 30, not cfg.GRATING_FRAMES=35), DT=0.048,
          SEQ_LEN=5
        ← clamp_values.pkl  [PRODUCER NOT FOUND ON THIS MACHINE]
        ← trained weights  ({stem}_val.pth from cfg.weight_stem, default
          l1=1, behave_dim=6, norm='zscore')
```

### Panels (pctchange: percent-change ΔFR overlay + MI histogram)

For each `bv ∈ {speed, eyerad, pitch, roll, phi, th}`, `panel_beh_{bv}_pctchange.{pdf,jpg}` shows:

- **Left sub-panel:** overlay using *Percent-change ΔFR* (Shared methods).
- **Right sub-panel:** *MI histogram* (Shared methods) — identical content to the canonical variant's right sub-panel.

**Inputs traced:** identical to the canonical panels above; the only difference is which inline-computed array (`R_meansub_hz` vs `R_pctchange`) feeds the overlay.

### `figure3_main.{pdf,jpg}` — 3 × 2 composite

3 rows × 2 cols layout (`GROUPS` table at cell-1 L2-5):
- Row 1 — *Arousal / state*: `panel_beh_speed`, `panel_beh_eyerad`
- Row 2 — *Head kinematics*: `panel_beh_pitch`, `panel_beh_roll`
- Row 3 — *Eye kinematics*: `panel_beh_phi`, `panel_beh_th`

All six sub-panels use the **canonical** (mean-subtracted) overlay variant. No additional methods beyond those already documented; `[INLINE-NOTEBOOK figure3_behavioral_modulation.ipynb cell 5]` for the gridspec assembly.

### Figure-level flags

- **`[HISTORY]`** The producer of `behavior_grid_results.pkl` was an older revision of `run_behavior_grid`; the current call site at `grating_replay.py:1056` has a positional-vs-keyword argument mismatch that would `TypeError` if executed. The file on disk is valid (its structure matches the function body's intent) but cannot be regenerated by the current script without a fix to either the signature or the call site. **Not a methods concern** — the documented procedure above is what produced the data; the bug only affects re-running. Filed separately as a code hygiene fix (post-figure3).
- **`[PRODUCER NOT FOUND ON THIS MACHINE]`** `clamp_values.pkl` (which feeds the behavioral z-score statistics into `run_behavior_grid`) has no producer in either the Mac REPO or the Ubuntu REF snapshot. The user notes that clamping values were adjusted across revisions; the `clamp_values.pkl` currently on disk is the version that produced this specific `behavior_grid_results.pkl`.
- **`[PARAM DIFF]`** `grating_frames` defaults to 30 in `run_behavior_grid` vs `cfg.GRATING_FRAMES = 35` used by `run_visual_grid`. Documented but intentional per the docstring's two-mode distinction (coarse-visual mode uses the shorter stimulus).
- **No `[INCONSISTENCY]`** raised. The Hz conversion difference (`/DT` vs `×1000/48`) is mathematically equivalent and is classified `[PARAM DIFF / no-op]` rather than divergent implementation.

---

## Figure 4 — Visual tuning modulation by behavioral state

Notebook: `figure4_visual_modulation.ipynb` (new 2026-05-28; built per the figure-notebook skill).

Producer chain (top of data flow → notebook):
```
train.py        → weights_behave/{stem}_*.pth, {stem}_summary.pkl  (r for load_neuron_mask)
grating_replay.py      → results/<ARCH>/grating_replay/grating_time_{state}.pkl
  (per-state mode)           for speed_stationary, speed_running, eyerad_P10, eyerad_P90
compute_tuning.py      → results/<ARCH>/tuning_stationary/tuning_all_states.pkl
figure4_visual_modulation.ipynb
                          → figures/<ARCH>/figure_4/panels/
```

States: locomotion = `speed_stationary` (baseline) vs `speed_running`; pupil = `eyerad_P10`
(baseline) vs `eyerad_P90`, within-behavior. Every metric panel traces through *Per-state tuning
metrics* (Shared methods); the good/bandpass populations are *Good-neuron inclusion mask* / *Bandpass-
neuron filter*. 26 single panels + reference composite; all saved via *Panel save*.

### Author-justification flags (`[NEEDS HUMAN]`)
- **OSI ≥ 0.15 filter on the preferred-orientation panels.** `OSI_TH = 0.15` `[INLINE-NOTEBOOK cell 0]`,
  applied on top of `good` (baseline-state OSI). Preferred orientation is undefined for neurons without
  statistically detectable orientation modulation; values returned by the vector-mean estimator in such cases reflect
  noise around an arbitrary peak rather than a real preferred angle. We therefore restrict the
  preferred-orientation stability analysis to neurons with baseline OSI ≥ 0.15, the lowest principled
  threshold for "detectable orientation tuning" in mouse V1. Results are qualitatively unchanged at
  OSI ≥ 0.30 (locomotion: median |Δ| = 7.44°, 86.2% within 30°; pupil: 10.33°, 83.1%) — see diagnostic
  strip in `figures/<ARCH>/explore/figure_4_example_browse/`.
- **Pupil baseline = `eyerad_P10` → `eyerad_P90` (within-behavior), not the legacy `speed_stationary`
  baseline** (decision D2). Within-behavior contrasts (P10 vs P90) isolate each behavior's effect on
  visual responses without confounding with co-varying behavioral state. For pupil specifically, the
  within-behavior contrast reveals a substantially larger firing-rate modulation (paired Cohen's d =
  1.06) than contrasts using a global stationary baseline, which clamps locomotion and indirectly other
  arousal-related behaviors. The legacy `speed_stationary` baseline was retired during the Figure 4
  finalization.
- **Cohen's d comparison uses different baselines per behavior** (locomotion stat→run vs pupil
  P10→P90). The two behaviors use different physiologically appropriate baselines: locomotion is
  contrasted against the rest-state (`speed_stationary` vs `speed_running`), the natural comparison
  given the literature on locomotion-induced gain; pupil is contrasted against its own contralateral
  clamp (`eyerad_P10` vs `eyerad_P90`), the within-behavior contrast that isolates pupil's effect.
  Cohen's d on paired neuron differences provides a common scale for comparing effect magnitudes across
  these heterogeneous baselines; this is acknowledged explicitly in the figure caption and methods.

### Locomotion section (`speed_stationary` vs `speed_running`)

**panel_schematic** — Illustrator-assembled placeholder; no computation. (*Panel save*)

**panel_psth_example** — single-neuron PSTH, two states. Method: *Two-state tuning / PSTH curve*.
Data: raw `grating_time` traces for the example neuron's preferred condition (pref ori × pref SF × max
contrast), rate-scaled by `DT`, onset marker at `GRAT_CLIP_START·DT`. Example `PSTH_EXAMPLE_IDX = 12`
(visually browsed, D5; algorithmic top-5 candidates retained as commented provenance + scratch strip).
No population stats. `[INLINE-NOTEBOOK cell panel_psth_example]`

**panel_fr_scatter** + **panel_fr_scatter_delta** — FR, stationary vs running. Methods: *Two-state
paired scatter* + *Companion Δ histogram*. Data: `fr_mean`. Stat: Wilcoxon signed-rank.
`[INLINE-NOTEBOOK cell panel_fr_scatter]`
`[INCONSISTENCY — RESOLVED 2026-05-28]` The locomotion FR scatter previously passed `fr_stat, fr_run`
**without** the `good` mask (all 223 finite neurons entered), while the pupil FR scatter applied it
(222), despite the locomotion cell's own comment reading "FR scatter (good neurons)". Fixed: the
locomotion FR scatter — and the composite's `gs[0,0]` loco-FR subplot, which had the same gap — now use
`plot_state_scatter_ax(ax, np.where(good, fr_stat, np.nan), np.where(good, fr_run, np.nan), …)`, matching
the pupil pattern. Both FR scatters are now N = 222 (re-run confirmed).

**panel_orientation_example** — single-neuron orientation tuning, two states. Method: *Two-state tuning
/ PSTH curve*. Data: `R[:, pref_sf_idx, max_contrast, ni]` rate-scaled by `DT`. `ORI_EXAMPLE_IDX = 14`
(browsed, D5). `[INLINE-NOTEBOOK cell panel_orientation_example]`

**panel_pref_orientation_scatter** + **panel_pref_orientation_scatter_delta** — preferred-orientation
stability, stationary vs running. Methods: *Preferred-orientation stability scatter* + *Companion Δ
histogram*. Data: `pref_ori_continuous`. Filter: `good & osi_stat ≥ 0.15` (baseline = speed_stationary;
see [NEEDS HUMAN]), n = 164. Title stats: median |Δ| = 7.66°, 82.3% < 30° (Wilcoxon-vs-0 p = 0.477, ns)
— from the 2026-05-28 regeneration; FINDINGS.md carries the `[VERIFY]` flag on these.
`[INLINE-NOTEBOOK cell panel_pref_orientation_scatter]`

**panel_osi_scatter** + **panel_osi_scatter_delta** — OSI, stationary vs running. Methods: *Two-state
paired scatter* + *Companion Δ histogram*. Data: `osi_po`. Filter: `good` (n = 222). Stat: Wilcoxon
signed-rank. `[INLINE-NOTEBOOK cell panel_osi_scatter]`

**panel_sf_tuning_example** — single-neuron SF tuning, two states (log x). Method: *Two-state tuning /
PSTH curve* (`log_x=True`). Data: `R[poi, sfs_nz, max_contrast, ni]` rate-scaled by `DT`, x = SF·
`CPD_SCALE`. `SF_EXAMPLE_IDX = 0` (browsed, D5). `[INLINE-NOTEBOOK cell panel_sf_tuning_example]`

**panel_sfbw_scatter** + **panel_sfbw_scatter_delta** — SF bandwidth, stationary vs running. Methods:
*Two-state paired scatter* + *Companion Δ histogram*. Data: `sf_bw_allori` (all-orientation-averaged
DoG). Filter: *Bandpass-neuron filter* (n = 157). Stat: Wilcoxon signed-rank.
`[INLINE-NOTEBOOK cell panel_sfbw_scatter]`

**panel_sfpref_scatter** + **panel_sfpref_scatter_delta** — preferred SF (cpd), stationary vs running.
Methods: *Two-state paired scatter* + *Companion Δ histogram*. Data: `sf_pref · CPD_SCALE`. Filter:
*Bandpass-neuron filter* (n = 157). Stat: Wilcoxon signed-rank.
`[INLINE-NOTEBOOK cell panel_sfpref_scatter]`

**panel_gain_by_pref_sf** — FR gain split by neuron preferred SF (low vs high). Methods: *Multi-group
gain violin* + *FR gain and per-SF gain zones*. Data: `fr_gain` within `bandpass`, split at the median
baseline `sf_pref`. Stat: **Mann-Whitney U** (two-sided; independent low- vs high-pref groups).
`[INLINE-NOTEBOOK cell panel_gain_by_pref_sf]` Minor: a vestigial placeholder line
(`_, p_lh = (None, wilcoxon) and (None, None)`) is overwritten immediately by the Mann-Whitney
computation — dead code, no effect; cleanup candidate.

**panel_gain_by_stim_sf** — FR gain split by stimulus-SF zone relative to neuron pref (below / at /
above). Methods: *Multi-group gain violin* + *FR gain and per-SF gain zones*. Data: `gain_below /
gain_at / gain_above` within `bandpass` (finite in all three zones). Stat: **Wilcoxon signed-rank**,
above vs at (paired). `[INLINE-NOTEBOOK cell panel_gain_by_stim_sf]`

**panel_gain_vs_bw** — gain at the above-pref SF zone vs Δ bandwidth (run − stat), per neuron. Inline
scatter (one-off, no shared plotter). Data: `gain_above` vs `bw_run − bw_stat` within `bandpass`. Stat:
**Pearson r** + p. `[INLINE-NOTEBOOK cell panel_gain_vs_bw]`

### Pupil section (`eyerad_P10` vs `eyerad_P90`, within-behavior — D2)

The pupil scatter panels mirror their locomotion counterparts exactly (same methods, pupil color
`COL_PUP`, P10/P90 data). Documentation reused:

**panel_pupil_fr_scatter** + **_delta** — FR, P10 vs P90. Methods: *Two-state paired scatter* +
*Companion Δ histogram*. Data: `fr_mean`. Filter: `good` (n = 222 — note this panel *does* apply
`good`; see the `[INCONSISTENCY]` above). Stat: Wilcoxon signed-rank (the large d ≈ 1.06 pupil-FR
effect). `[INLINE-NOTEBOOK cell panel_pupil_fr_scatter]`

**panel_pupil_pref_orientation_scatter** + **_delta** — preferred-orientation stability, P10 vs P90.
Methods: *Preferred-orientation stability scatter* + *Companion Δ histogram*. Filter:
`good & osi_p10 ≥ 0.15` (baseline = eyerad_P10; see [NEEDS HUMAN]), n = 158. Title stats: median |Δ| =
11.66°, 79.1% < 30° (p = 0.138, ns) — 2026-05-28 regeneration; `[VERIFY]` in FINDINGS.md.
`[INLINE-NOTEBOOK cell panel_pupil_pref_orientation_scatter]`

**panel_pupil_osi_scatter** + **_delta** — OSI, P10 vs P90. Methods: *Two-state paired scatter* +
*Companion Δ histogram*. Data: `osi_po`. Filter: `good`. Stat: Wilcoxon signed-rank.
`[INLINE-NOTEBOOK cell panel_pupil_osi_scatter]`

**panel_pupil_sfpref_scatter** + **_delta** — preferred SF (cpd), P10 vs P90 (expected null). Methods:
*Two-state paired scatter* + *Companion Δ histogram*. Data: `sf_pref · CPD_SCALE`. Filter:
*Bandpass-neuron filter*. Stat: Wilcoxon signed-rank.
`[INLINE-NOTEBOOK cell panel_pupil_sfpref_scatter]`

### Comparison panel

**panel_locomotion_vs_pupil_d** — paired Cohen's d for FR, OSI, SF_pref, SF_BW under each behavior on a
common scale. Method: *Paired Cohen's d*. Per metric: d on the locomotion pair (stat→run) and the pupil
pair (P10→P90), each within that metric's filter (FR/OSI = `good`; SF_pref/SF_BW = `bandpass`). Grouped
bar chart, inline (one-off); no p-values drawn. First-draft styling (D9). See [NEEDS HUMAN] re:
different baselines per behavior. `[INLINE-NOTEBOOK cell panel_locomotion_vs_pupil_d]`

### Composite

**figure_4_composite** — 3×4 gridspec re-calling *Two-state paired scatter* / *Multi-group gain violin*
on the same data for visual inspection. D8 reference artifact, **not** the canonical figure (the single
panels feed the Illustrator assembly). `[INLINE-NOTEBOOK cell composite]`

### Self-check

Non-panel verification cell: asserts all 27 expected `panel_*.pdf` exist and lints the figure-notebook
principles (no `def`, exactly one `figure_style(` call, no absolute paths). The cell excludes itself
from the lint via a `[lint-self]` sentinel because it contains the search strings literally. Final run:
27/27 saved; def 0 / figure_style 1 / abs-path 0. `[INLINE-NOTEBOOK cell self-check]`

### Figure-level flags
- **`[INCONSISTENCY — RESOLVED 2026-05-28]`** locomotion `panel_fr_scatter` (and composite `gs[0,0]`)
  now apply the `good` mask, matching the pupil FR scatter (both N = 222). Fixed in the Part-A pass.
- **`[NEEDS HUMAN]` ×3 — filled 2026-05-28**: OSI ≥ 0.15 pref-ori filter; pupil P10→P90 baseline (D2);
  Cohen's d different baselines per behavior (rationale now in the Author-justification block above).
- The pref-orientation stability numbers (7.66°/82.3% loco; 11.66°/79.1% pupil) are from the
  2026-05-28 regenerated pickle, **confirmed 2026-05-28** (FINDINGS.md `[VERIFY]` tags removed).
- **Refactor-into-`src/` candidates**: *FR gain and per-SF gain zones* (inline); the one-off inline
  scatter/bar panels (panel_gain_vs_bw, panel_locomotion_vs_pupil_d) if reused by a future figure.

---

## Figure 2 — Cell-type tuning differences (BW vs NW; model validation)

Notebook: `figure2_cell_types.ipynb` (new 2026-05-28). Claim: the model reproduces Niell-2008-style
head-fixed mouse-V1 cell-type tuning differences. **Single-state `speed_stationary`**
(head-fixed-equivalent; D1 — see `archive/exploratory/figure_2/FIGURE_PLAN.md` for why single-state over
response-avg-13). **Unpaired** BW-vs-NW comparison (different neurons) → **Mann-Whitney U** throughout.
No producer change; no pkl regeneration. Producer chain: `train.py` → weights/summary;
`grating_replay.py` (per-state) → `grating_time_speed_stationary.pkl`; `compute_tuning.py` →
`tuning_all_states.pkl`. The notebook reads `M['speed_stationary']` + the grating-time file.

### Cell 1 — populations, masks, response tensor
- **good / BW / NW** via *Good-neuron inclusion mask* + *Cell-type (BW/NW) waveform classification*
  (Shared methods) — N = 222; **150 BW / 72 NW**.
- **bandpass** (SF panels) = *Bandpass-neuron filter* (`good & sf_ok & ~sf_is_lp & lp_ratio <
  cfg.LP_THRESHOLD`, 0.65) from `speed_stationary` → 117 BW / 40 NW.
- **LP (low-pass)** `[NEW — figure-2-specific]`: `good & (lp_ratio ≥ cfg.LP_THRESHOLD)` — the compound
  SF=0 full-field-flicker criterion (SF0 response ≥ 0.65 × peak grating response; `lp_ratio` =
  SF0 / best-non-zero-SF, the stored field). → BW 33 / NW 32 (22.0% / 44.4% of each type). Only the
  SF-bandwidth panel uses LP (its categorical bar); the SF-preference panel excludes LP (bandwidth is
  undefined for LP cells). `[INLINE-NOTEBOOK cell 1]`
- **R tensor** from `grating_time[5:].mean` (single state; same reconstruction as Figure 4) for example
  panels. `[INLINE-NOTEBOOK cell 1]`

### Example-cell selection (D4) `[NEW — figure-2-specific]`
Per cell type, the cell with the smallest **combined distance to the per-type median** across OSI +
SF_pref + SF_BW (median-centered, MAD-scaled, Euclidean; over that type's bandpass cells). Top-5
shortlist per type → scratch diagnostics; default to top-1 (**BW #92, NW #111**), browsable. The same
pair carries across the orientation / SF / contrast example panels. `[INLINE-NOTEBOOK cell
"Example-pair selection"]`

### Section 1 — raw response traces
**panel_response_traces_example** — BW + NW grating temporal traces. Method: *Two-state tuning / PSTH
curve* (Shared) in "two-cells, one-state" mode (BW/NW colours + labels, no SEM); blank/onset window via
an inline `axvspan` + `onset_line`. Data: each example cell's `grating_time` at its preferred condition.
No population stat. `[INLINE-NOTEBOOK cell panel_response_traces_example]`

### Section 2 — example tuning curves (BW #92, NW #111)
All three use *Two-state tuning / PSTH curve* (Shared), two-cells-one-state mode, on the
`speed_stationary` R tensor; no population stat:
- **panel_orientation_example** — FR vs orientation at each cell's pref SF, max contrast.
- **panel_sf_example** — FR vs SF (log x, cpd) at each cell's pref orientation.
- **panel_contrast_example** — FR vs contrast at pref ori × pref SF; optional Naka-Rushton overlay
  (`R(c)=B + R_max·c^n/(c50^n + c^n)`, params from stored `crf_n`/`crf_c50`, drawn inline).

### Section 3 — mirrored histograms (BW up / NW down; MWU; titles via `p_to_label`; mean lines on)
All use *Unpaired mirrored histogram* (Shared); metric fields are the Shared *Per-state tuning metrics*;
LP cells excluded from the MWU test on SF panels.
- **panel_osi_hist** — `osi_po`, all good. p < 0.0001 **** (BW > NW).
- **panel_sfpref_hist** — `sf_pref` × (1/120) cpd, **bandpass only**, log x. p < 0.0001 **** (BW > NW).
- **panel_sfbw_hist** — `sf_bw_allori` (oct), bandpass continuous **+ embedded L.P. bar**. p = 0.00043
  *** (BW < NW).
- **panel_dsi_hist** — `dsi_pn`, all good. p = 0.00088 *** (BW > NW).
- **panel_tw_hist** — `tw` (circular SD, deg), all good. p < 0.0001 **** (BW < NW).
(Median values → FINDINGS.md §Figure 2.)

### Section 4 — violins (MWU)
**panel_{osi,sfpref,sfbw,dsi,tw}_violin** — *Unpaired two-population violin* (Shared) on the same
populations as the matching histogram (sfpref/sfbw bandpass-only; no LP bar on violins — that lives on
the histogram). p-values identical to the histograms by construction (same data + test).
`[INLINE-NOTEBOOK cells panel_*_violin]`

### Composite
**figure_2_composite** — 3×3 gridspec (3 example curves + 5 histograms; one blank slot), reference
render only; violins omitted (hist-vs-violin chosen in Illustrator). `[INLINE-NOTEBOOK cell composite]`

### Self-check
Asserts the 15 expected `panel_*.pdf` exist + lints (no `def`, one `figure_style(`, no abs paths) with
the `[lint-self]` sentinel. Final run: 15/15; def 0 / figure_style 1 / abs-path 0.

### Figure-level notes
- **Stats framework `[PARAM DIFF]`**: unpaired Mann-Whitney U (BW vs NW are different neurons) vs Figure
  4's paired Wilcoxon (same neurons, two states) — intentional, different comparison, not an
  inconsistency. No Cohen's d (titles carry p + stars).
- **Single-state canonical** (head-fixed-equivalent), not response-avg-13 — documented rationale in
  FIGURE_PLAN §"Alternatives considered"; not a flag.
- **F1/F0 dropped** from the main figure (SI material): all model F1/F0 < 1 due to Softplus + 5-frame
  temporal integration (architectural); the §2.5 caveat would move to an SI F1/F0 panel if ever added.
- **Schematic + waveform panels**: Illustrator-only, not produced by the notebook (see *Cell-type
  (BW/NW) waveform classification*).
- No `[INCONSISTENCY]`, no `[UNRESOLVED]` raised.

---

## Figure 5 — Allen RSA (digital twin generalizes zero-shot to head-fixed V1)

Notebook: `figure5_allen_rsa.ipynb` (new 2026-05-29). Claim: a twin trained only on freely-moving mouse
V1 generalizes zero-shot to head-fixed Allen Neuropixels V1 under natural movies — twin-vs-Allen RSA is
statistically indistinguishable from Allen inter-mouse RSA. **Per-session** analysis throughout. All RSA
methods are in Shared methods above; the notebook is assembly (loads precomputed RSA, derives only
display quantities). Producer chain:
```
allen_extract.py          → results/general/allen_data/  (session_*_responses_hz_responsive.npy ×26,
  [ubuntu-gpu]                  clip_frame_indices.npy, natural_movie_one_frames.npy, metadata.json)
allen_rsa.py              → results/<ARCH>/allen_rsa/allen_rsa_results.pkl, model_predictions.npz
  [ubuntu-gpu]                  (twin inference + RSA + pixel/untrained baselines + noise ceiling + perm null)
allen_cross_mouse_rsa.py  → results/<ARCH>/allen_rsa/cross_mouse_rsa.pkl  (per-session inter-mouse
  [Mac 2026-05-29]              RSA distribution + Mann-Whitney; regenerated single-vintage)
figure5_allen_rsa.ipynb      → figures/<ARCH>/figure_5/panels/
```

### Author-justification flag (`[NEEDS HUMAN]` — filled)
- **Per-session independence.** The analysis treats each Allen session as an independent observation;
  the 325 inter-mouse RSA pairs are over all session pairs (`C(26,2)`), and multiple sessions from the
  same Allen mouse are **not** corrected for within-mouse correlation. This matches the convention in the
  mouse-V1 Neuropixels (ecephys) literature and the granularity of panels D/E (both keyed on session-level
  units). Within-mouse non-independence is acknowledged in the figure caption/methods rather than corrected
  analytically. (Stated per the author's instruction at write-up time.)

### Cell 1 — data load
Loads `allen_rsa_results.pkl` (per-session trained / untrained / pixel RSA dicts; `noise_ceiling_upper` =
cv, `noise_ceiling_lower` = inclusive), `cross_mouse_rsa.pkl` (`inter_mouse_rhos` 325, `inter_mouse_pairs`,
`mw_p_model_vs_inter_mouse`), `model_predictions.npz`, `metadata.json`. Derives (pure indexing): per-session
inter-mouse mean from `inter_mouse_pairs` (panel D x), `n_units` per session from response-file shapes
(panel E x), and the panel-B example RDMs via `compute_correlation_rdm` (display mirror). `[INLINE-NOTEBOOK
cell 1]`

### Panel B — `panel_responses_rdms` + `panel_responses_rdms_rank`
Example-session population responses + RDMs (Allen vs twin), in two RDM-display variants. Methods: *RSA
display plotters* (`plot_response_heatmap_ax`, `plot_rdm_ax`) + *Correlation-distance RDM* (display mirror).
Data: Allen session **757216464** response file + `model_predictions.npz["070921_J553RT"]` (108 units).
Example IDs are Cell-0 constants — representative pick: Allen session whose trained RSA (0.351) is nearest
the population median (0.356); twin mouse with the most predicted units. `_rank` variant calls
`plot_rdm_ax(..., rank_transform=True)` on both RDMs → shared [0, 1] colorbar (canonical per Kriegeskorte
2008 / Nili 2014). No population stat. `[INLINE-NOTEBOOK cells panel B, panel B-rank]`

### Panel C — `panel_rsa_swarm`
4-group RSA swarm + noise-ceiling band + "% NC". Method: *RSA display plotters* (`plot_rsa_swarm_ax`).
Groups: `inter_mouse_rho` (325, *Per-session inter-mouse RSA distribution*), `trained_rho` (26),
`pixel_rho` (26), `untrain_rho` (26) (*Twin / untrained / pixel RDMs*). Band = (cv 0.509, inclusive 0.555)
(*Noise ceiling*); "% NC" = mean(trained)/cv = **67%**. Brackets: inter-mouse↔trained = **Mann-Whitney U**
(loaded `mw_p_model_vs_inter_mouse` = 0.073, ns; *Per-session inter-mouse RSA distribution*); trained↔
untrained = **Wilcoxon signed-rank** (paired by session, n=26; p = 3.76e-5, ****). The Wilcoxon p is
computed **inline** in the panel cell (`from scipy.stats import wilcoxon`), not stored —
**refactor/store candidate** (matches the Fig 2/4 inline-bracket-stats precedent). `[INLINE-NOTEBOOK cell
panel C]`

### Panel D — `panel_rsa_vs_session`
Twin RSA vs per-session inter-mouse RSA. Method: *RSA display plotters* (`plot_rsa_scatter_ax`). x =
per-session inter-mouse mean (derived in Cell 1), y_main = `trained_rho`, y_ctrl = `untrain_rho`. Stat:
**Spearman** (in-plotter) — trained ρ = +0.82 (p = 3.4e-7, ****), untrained ρ = +0.06 (ns). `[INLINE-NOTEBOOK
cell panel D]`

### Panel E — `panel_rsa_vs_nunits`
Twin RSA vs # recorded Allen units per session. Method: *RSA display plotters* (`plot_rsa_scatter_ax`). x =
`n_units` (37–101), y_main = `trained_rho`, y_ctrl = `untrain_rho`. Stat: **Spearman** — trained ρ = +0.53
(p = 5.7e-3, **), untrained ρ = −0.15 (ns). `[INLINE-NOTEBOOK cell panel E]`

### Composite + self-check
**figure_5_composite** — 2×4 gridspec re-calling the same axes-level helpers (rank-transformed RDMs in the
overview); reference render, not the Illustrator target. **Self-check** — asserts the 5 expected
`panel_*.pdf` exist + lints (no `def`, one `figure_style(`, no abs paths) with the `[lint-self]` sentinel;
final run 5/5, lint clean. Panel A (schematic) is Illustrator-only, not counted. `[INLINE-NOTEBOOK cells
composite, self-check]`

### Figure-level flags
- **`[PARAM DIFF]`** example-RDM display helper (`analysis_rsa.compute_correlation_rdm`: 120 bins,
  mean-center + L2-norm + 1−cosine) vs producer (`05_allen_rsa.compute_rdm`: 122 aligned bins, `pdist`
  correlation). The distance metric is mathematically identical (1−cosine of mean-centered vectors =
  1−Pearson = correlation distance); only the subsample differs. Display-only; headline RSA loaded from the
  producer. Not an inconsistency.
- **`[PARAM DIFF / naming]`** `noise_ceiling_upper` holds the cross-validated (LOO) bound = canonical %
  denominator; see *Noise ceiling* shared method.
- **`[HISTORY-RESOLVED]`** `cross_mouse_rsa.pkl` regenerated on the Mac 2026-05-29 (26-session single
  vintage); supersedes the Apr-14 03:17 10-session/5-model partial. ALL_RESULTS §7.1's older numbers
  (0.394 / 0.355 / p=0.925 / 74% NC) were a mix of three development vintages — superseded; see FINDINGS
  §Figure 5 and the figure_5 EXPLORATION_LOG.
- **Refactor candidate**: the inline trained-vs-untrained Wilcoxon (panel C) could move into
  `allen_cross_mouse_rsa.py` and be loaded. No `[INCONSISTENCY]`, no `[UNRESOLVED]` raised.

---

## Figure S — Allen cross-dataset prediction (SIfig:allenpred)

### Cross-dataset prediction score (CC_norm; normalized correlation)
The freely-moving twin's frozen visual–behavioral core (BatchNorm recalibrated on the target domain,
AdaBN; behavior clamped neutral) is given a new per-session linear readout fit on a subset of Allen
natural-movie responses, and single-neuron predictions are evaluated on held-out movie repeats.
Per-neuron prediction quality = **normalized correlation CC_norm = r / CC_max**, where r is the
single-neuron Pearson correlation between predicted and recorded responses (each smoothed with the twin's
K = 11 ≈ 0.5 s kernel) and **CC_max is the reliability ceiling** — the maximum correlation achievable
given trial-to-trial variability across repeated movie presentations (Schoppe et al. 2016 normalized CC;
CC_max = √(SP/TP) from the across-repeat signal/total-power decomposition). CC_norm is therefore the
fraction of the **achievable correlation (the correlation ceiling)**, NOT the fraction of explainable
variance: CC_norm = 0.21 means the prediction reaches **21% of the correlation ceiling**. Trained-core
median CC_norm = **0.208** vs random-core **0.085** (Wilcoxon signed-rank **p = 4.2 × 10⁻²⁴**, n = **714**
neurons, 10 sessions); the trained median exceeds random in all 10 sessions. Reused by: SIfig:allenpred
panels B (distribution) and C (per-session medians).
