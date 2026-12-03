"""
plot_utils.py
=============
Shared plotting helpers for all figure scripts (Figures 2–6 + MEI figure).

Usage
-----
    from src.plot_utils import figure_style, _cm, COL_FULL, COL_STATIONARY, COL_LOCOMOTION
    figure_style()          # call once per script / notebook

Style spec (Neuron submission)
------------------------------
    Font:        Source Sans 3 (bundled in assets/fonts/), 7pt for ALL text
    Spines:      1.0 pt, bottom + left only (sns.despine per axis)
    Ticks:       3.5 pt major, 1.5 pt minor, 1.0 pt wide
    Export:      transparent PDF (pdf.fonttype=42) + 300 dpi JPG
    Sizing:      cm-based; Neuron column widths hard-coded below
    ink/info:    minimise – no box, no grid, no title unless required
"""

from pathlib import Path as _Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.stats import wilcoxon, mannwhitneyu, pearsonr, spearmanr, linregress, rankdata
from scipy.ndimage import gaussian_filter1d

_cm = 1 / 2.54


def _sparse_ticks(ax, *, x=True, y=True, n=4):
    """Cap a continuous axis at ~3–4 nicely-placed major ticks (figure-notebook visual discipline:
    emphasize the data, not the scaffolding). `n` is the max tick count; pass x=False / y=False to
    leave a categorical or already-explicit axis untouched. Use this instead of matplotlib's default
    locator (which over-ticks) whenever a plotter draws a continuous axis."""
    if x:
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=n - 1, min_n_ticks=3))
    if y:
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=n - 1, min_n_ticks=3))


# ═══════════════════════════════════════════════════════════════════════════
# Centralized figure parameters — change here, applies everywhere
# ═══════════════════════════════════════════════════════════════════════════

# Color palette (Marius's base palette — index-stable, do not reorder)
PALETTE = ['#000000', '#29AF8C', '#97BE49', '#3D9CCC', '#7C60C6', '#D58C2E', '#C9492C', '#44546A']

# ── Cell type colors (RESERVED — do not reuse in other figures) ────────────
# Blue (#3D9CCC) = excitatory / broad waveform
# Red  (#C9492C) = inhibitory / narrow waveform
COL_EXC       = "#3D9CCC"   # broad waveform / excitatory
COL_INH       = "#C9492C"   # narrow waveform / inhibitory
COL_EXC_LIGHT = "#92c5de"
COL_INH_LIGHT = "#f4a582"

# RSA palette (Figure 5 — Allen RSA). Distinct from the cell-type COL_EXC/COL_INH.
COL_MODEL   = "#5B8DB8"   # steel blue — trained twin
COL_IM      = "#3DAA7D"   # teal-green — inter-mouse (Allen↔Allen)
COL_UNTRAIN = "#888888"   # grey — untrained baseline
COL_PIXEL   = "#B0B8C4"   # light blue-grey — pixel baseline
COL_GLM     = "#C77CA6"   # muted mauve — bottom-up Parker-2022 GLM control (Figure 5)
COL_NC      = "#DDDDDD"   # noise-ceiling band
COL_ALLEN   = "#4A4A8A"   # dark blue-purple — Allen V1
COL_TWIN    = "#8B4513"   # warm brown — twin

# ── Behavioral state colors ────────────────────────────────────────────────
# Used in ALL figures that compare stationary vs. locomotion.
# Deliberately NOT blue/red (those are reserved for exc/inh cell types above).
#   Stationary → dark slate  (#44546A) — calm, low-energy
#   Locomotion → amber       (#D58C2E) — active, warm
COL_STATIONARY = "#44546A"   # dark slate  — stationary / low-speed
COL_LOCOMOTION = "#E2711D"   # orange      — running / fast locomotion
#   Changed 2026-09-22 from #D58C2E (amber): against the brown/tan eye-position colours
#   (#8C5A3C, #C0906B) the amber read as yellow-brown and was hard to tell apart in Figure 1B.
#   BEHAV_COLORS['speed'] is kept identical to this on purpose — one variable, one colour
#   everywhere -- so Figures 3 and 4 pick the new hue up when they are next re-run.
COL_NEUTRAL    = "#555555"   # mid-gray    — pooled / neither condition

# ── Behavioral variable colors ─────────────────────────────────────────────
# One color per behavioral variable for the behavioral tuning SI figure.
# Chosen to be visually distinct and not conflict with reserved palette colors.
BEHAV_COLORS = {
    # Harmonised 2026-07-30 into three visual FAMILIES, and locked to Figure 4 where they overlap.
    # Previously all six were unrelated hues; speed/pupil disagreed with Figure 4 (orange-red and
    # teal-green here vs amber and purple there), and the old eye-vertical lavender was close enough
    # to Figure 4's pupil purple that one hue carried two meanings across the paper.
    "speed":  "#E2711D",   # == COL_LOCOMOTION — same variable, same colour as Figure 4
    "eyerad": "#7B5EA7",   # == COL_PUP        — same variable, same colour as Figure 4
    "pitch":  "#2F6F5E",   # head family, dark
    "roll":   "#5FA68C",   # head family, light
    "phi":    "#8C5A3C",   # eye family, dark  (sienna — NOT blue: blue is COL_EXC in Fig 2)
    "th":     "#C0906B",   # eye family, light (tan)
}

# Per-mouse colors (consistent across all figures)
COL_MOUSE = {
    "070921_J553RT": "#3D9CCC",
    "110421_J569LT": "#29AF8C",
    "101521_J559NC": "#7C60C6",
}

# Golden ratio
PHI = (1 + np.sqrt(5)) / 2

# ═══════════════════════════════════════════════════════════════════════════
# Centralised panel size definitions
# ─────────────────────────────────────────────────────────────────────────
# All sizes in cm for human readability; converted to matplotlib inches via _cm.
# Rule: the SAME panel type must be the SAME size across ALL figures so that
# Illustrator assemblies are consistent.  Adjust values here ONLY — never
# hard-code sizes in individual figure scripts.
#
# For violin / strip / bar plots the width SCALES with the number of groups
# (so each group stays the same visual width regardless of how many groups
# the panel has).  Use panel_size('violin', n_groups=3) etc.
# ═══════════════════════════════════════════════════════════════════════════

# ── Fixed-size panel types ────────────────────────────────────────────────
PANEL_SIZES = {
    # ── Shared across figures ─────────────────────────────────────────────
    # Paired before/after state scatters with a unity line. Unified 2026-09-22 on Figure 4's
    # square 3.2 cm (Figure 1's two S1 scatters were 5.0 x 4.6 and shrink to match).
    "scatter":            (3.2 * _cm, 3.2 * _cm),

    # ── Figure 1 ──────────────────────────────────────────────────────────
    # NB: not called "strip" — panel_size() reserves 'strip'/'violin' for the group-scaled
    # branch below, which would shadow a fixed entry of that name.
    "strip_accuracy":     (4.2 * _cm, 4.4 * _cm),   # 1D per-neuron accuracy strip
    "curve":              (5.4 * _cm, 4.4 * _cm),   # 1E cross-mouse generalization
    "example_streams":    (6.5 * _cm, 8.0 * _cm),   # 1B aligned world view / behaviour / raster
    "delta_hist":         (3.4 * _cm, 3.0 * _cm),   # companion delta histogram (S1)

    # ── Figure 2 ──────────────────────────────────────────────────────────
    "hist_celltype":      (3.2 * _cm, 2.5 * _cm),   # BW/NW mirrored histogram
    "violin_celltype":    (2.6 * _cm, 3.4 * _cm),   # BW/NW violin pair (2 groups)
    "example_trace":      (3.2 * _cm, 2.5 * _cm),   # example tuning / trace panel

    # ── Figure 3 ──────────────────────────────────────────────────────────
    "exemplar_block":     (5.4 * _cm, 9.8 * _cm),   # 3x2 behavioural exemplar block
    "violin_behaviour":   (4.2 * _cm, 4.5 * _cm),   # six-behaviour MI violins
    "summary":            (5.0 * _cm, 4.5 * _cm),   # strength-vs-direction summary
    "si_wide":            (7.0 * _cm, 4.6 * _cm),   # SI panels

    # ── Figure 4 ──────────────────────────────────────────────────────────
    "delta_hist_compact": (1.8 * _cm, 1.4 * _cm),   # delta under the compact scatters
    "example_trace_compact": (3.4 * _cm, 2.6 * _cm),
    "example_pair":       (3.4 * _cm, 4.8 * _cm),   # two stacked example curves sharing an x axis
    "seed_curves":        (8.6 * _cm, 4.0 * _cm),   # several model curves overlaid, SI
    "violin_state":       (3.2 * _cm, 3.2 * _cm),
    "bars":               (3.4 * _cm, 3.0 * _cm),
    "gain_curve":         (5.0 * _cm, 4.4 * _cm),   # 4H gain vs spatial frequency
    "forest":             (5.6 * _cm, 4.6 * _cm),   # 4I/4J across-behaviour forest

    # ── Figure 5 ──────────────────────────────────────────────────────────
    "resp_rdm":           (8.6 * _cm, 7.4 * _cm),   # 2x2 heatmaps over RDMs
    # 5C swarm and 5D/E scatters are the SAME size by design -- do not fold into "scatter".
    "rsa_panel":          (5.8 * _cm, 4.6 * _cm),
    "converge":           (5.6 * _cm, 4.2 * _cm),   # SI convergence curve
}

# NOTE (2026-09-22). These are the sizes ACTUALLY in use, lifted out of the five notebooks'
# private SZ_* blocks so they live in one place. They are deliberately NOT unified beyond the
# "scatter" case: several near-duplicates remain (delta_hist vs delta_hist_compact,
# example_trace vs example_trace_compact, three violin variants) because the panels differ in
# role and density, and unifying them would resize panels across every figure and force a full
# Illustrator re-assembly. Unification is post-submission work.
#
# The previous contents of this dict were aspirational values that no notebook ever used and
# that matched none of the real sizes (e.g. "scatter" 4.0 x 4.0 against a real 5.0 x 4.6 and
# 3.2 x 3.2). They were replaced rather than kept, to avoid two competing sources of truth.

# ── Group-scaled panel types (width = n_groups × per-group width) ─────────
# Height is fixed; width grows linearly so each group occupies equal space.
_VIOLIN_GROUP_W_CM = 1.4   # cm of plot width allocated per violin group
_STRIP_GROUP_W_CM  = 1.3   # cm of plot width allocated per jitter-strip group
_VIOLIN_H_CM       = 3.5   # fixed height for all violin / strip panels


_RESERVED_GROUP_TYPES = ("violin", "strip")
_collisions = sorted(set(PANEL_SIZES) & set(_RESERVED_GROUP_TYPES))
if _collisions:
    raise RuntimeError(
        f"PANEL_SIZES keys {_collisions} collide with the group-scaled types "
        f"{list(_RESERVED_GROUP_TYPES)}; panel_size() would silently shadow the fixed value. "
        f"Rename the fixed entry."
    )


def panel_size(ptype, n_groups=1):
    """
    Return ``(width_inches, height_inches)`` for a panel of the given type.

    Parameters
    ----------
    ptype : str
        One of the keys in ``PANEL_SIZES``, or ``'violin'`` / ``'strip'``
        for group-scaled plot types.
    n_groups : int
        Number of groups / conditions in the panel.  Only used for the
        group-scaled types ``'violin'`` and ``'strip'``; ignored otherwise.

    Returns
    -------
    (width, height) : tuple of float
        Dimensions in matplotlib figure-inches.

    Examples
    --------
    >>> panel_size('scatter')           # → (3.2*_cm, 3.2*_cm)
    >>> panel_size('violin', 3)         # → (3*1.4*_cm, 3.5*_cm)
    >>> panel_size('strip',  2)         # → (2*1.3*_cm, 3.5*_cm)
    """
    if ptype == 'violin':
        return (_VIOLIN_GROUP_W_CM * n_groups * _cm, _VIOLIN_H_CM * _cm)
    if ptype == 'strip':
        return (_STRIP_GROUP_W_CM * n_groups * _cm, _VIOLIN_H_CM * _cm)
    if ptype in PANEL_SIZES:
        return PANEL_SIZES[ptype]
    raise ValueError(
        f"Unknown panel type '{ptype}'. "
        f"Valid fixed types: {sorted(PANEL_SIZES)}; "
        f"group-scaled types: 'violin', 'strip'."
    )


# One bin count for every population histogram in the paper, so bar width reads consistently
# from panel to panel. Figure 1 used 22 and Figures 2/4 used 15 before this was centralised.
HIST_BINS = 15

PANEL_DPI = 300

# Convenience converters
def cm(x):  return x * _cm
def mm(x):  return x * _cm / 10

# Neuron journal column widths (converted to matplotlib inches)
COL_SINGLE = 8.5  * _cm
COL_1_5    = 11.4 * _cm
COL_FULL   = 17.4 * _cm


# ═══════════════════════════════════════════════════════════════════════════
# Core style function
# ═══════════════════════════════════════════════════════════════════════════

_BUNDLED_FONT_DIR = _Path(__file__).resolve().parent.parent / "assets" / "fonts"
_FONT_REGISTERED = None


def _register_bundled_fonts():
    """
    Register the bundled Source Sans 3 faces with matplotlib and return the family name to use.

    Returns "Source Sans 3" when the bundled TTFs (or a system install) are available, else
    "Arial". Runs once per session; the result is cached.
    """
    global _FONT_REGISTERED
    if _FONT_REGISTERED is not None:
        return _FONT_REGISTERED
    from matplotlib import font_manager
    try:
        if _BUNDLED_FONT_DIR.is_dir():
            for _ttf in sorted(_BUNDLED_FONT_DIR.glob("SourceSans3-*.ttf")):
                font_manager.fontManager.addfont(str(_ttf))
        names = {f.name for f in font_manager.fontManager.ttflist}
        _FONT_REGISTERED = "Source Sans 3" if "Source Sans 3" in names else "Arial"
    except Exception:
        _FONT_REGISTERED = "Arial"
    return _FONT_REGISTERED


def figure_style(font_size=7):
    """
    Apply publication-quality rcParams for a Neuron figure panel.

    Call once at the top of each figure script (or before each standalone
    panel).  Uses pure rcParams — no seaborn theme interference.

    Parameters
    ----------
    font_size : int, default 7
        Font size (pt) for EVERY text element — labels, titles, ticks and legends alike.

        Until 2026-09-22 ticks and legends were set one point smaller than labels. That two-tier
        convention is gone: a single size is what the manuscript specifies, and the hidden second
        tier made panels disagree with each other depending on which elements they used.
    """
    # ── Patch matplotlib PDF backend for FreeType StyleFlags enum crash ───
    # Affects some font files on certain matplotlib/Python versions.
    # Applied once here so every notebook that calls figure_style() is fixed.
    try:
        import matplotlib.backends.backend_pdf as _mpdf
        if not getattr(_mpdf.PdfFile, '_style_flags_patched', False):
            _orig_embedTTF = _mpdf.PdfFile.embedTTF
            def _safe_embedTTF(self, filename, characters):
                try:
                    return _orig_embedTTF(self, filename, characters)
                except Exception:
                    return None
            _mpdf.PdfFile.embedTTF = _safe_embedTTF
            _mpdf.PdfFile._style_flags_patched = True
    except Exception:
        pass

    # ── font: Source Sans 3, bundled with the repository ──────────────────
    # The faces live in assets/fonts/ (SIL OFL, redistributable) and are registered directly with
    # matplotlib, so typography reproduces on any machine without a system font install. The old
    # implementation probed findSystemFonts() and fell back to Arial when Source Sans 3 was
    # absent — which it was on the authoring machine, so every figure was silently set in Arial
    # while the code and the style spec both claimed otherwise.
    _font = _register_bundled_fonts()

    tick_size = font_size          # one size for everything (see the docstring)

    rc = {
        # ── Font ────────────────────────────────────────────────────────
        "font.family":             "sans-serif",
        "font.sans-serif":         [_font, "Arial", "Helvetica", "DejaVu Sans"],
        "font.size":               font_size,
        "axes.labelsize":          font_size,
        "axes.titlesize":          font_size,
        "xtick.labelsize":         tick_size,
        "ytick.labelsize":         tick_size,
        "legend.fontsize":         tick_size,
        "legend.title_fontsize":   font_size,

        # ── Spines & ticks ───────────────────────────────────────────────
        "axes.linewidth":          1.0,
        "axes.spines.top":         False,
        "axes.spines.right":       False,
        "axes.spines.left":        True,
        "axes.spines.bottom":      True,
        "xtick.major.width":       1.0,
        "ytick.major.width":       1.0,
        "xtick.major.size":        3.5,
        "ytick.major.size":        3.5,
        "xtick.minor.width":       0.6,
        "ytick.minor.width":       0.6,
        "xtick.minor.size":        1.5,
        "ytick.minor.size":        1.5,
        "xtick.direction":         "out",
        "ytick.direction":         "out",

        # ── Lines & markers ──────────────────────────────────────────────
        "lines.linewidth":         1.0,
        "lines.markersize":        3.0,

        # ── Legend ───────────────────────────────────────────────────────
        "legend.frameon":          False,
        "legend.handlelength":     1.5,
        "legend.handletextpad":    0.4,
        "legend.borderaxespad":    0.3,

        # ── Figure / saving ──────────────────────────────────────────────
        "figure.facecolor":        "white",
        "axes.facecolor":          "none",
        "figure.dpi":              150,          # screen preview quality
        "savefig.dpi":             300,          # print/submission quality
        "savefig.transparent":     True,
        "savefig.bbox":            "tight",
        "savefig.pad_inches":      0.02,

        # ── PDF / vector export ──────────────────────────────────────────
        "pdf.fonttype":            42,           # TrueType → editable in Illustrator
        "ps.fonttype":             42,
        "svg.fonttype":            "none",
    }
    matplotlib.rcParams.update(rc)


def p_to_stars(p):
    """Convert p-value to significance stars string."""
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 5e-2: return "*"
    return "ns"


def p_to_label(p):
    """Compact 'p-value + stars' label for panel titles.

    e.g. 'p<0.0001 ****', 'p=0.003 **', 'ns'. Single-source companion to
    p_to_stars; keeps one p-formatting convention across panels.
    """
    if not np.isfinite(p):
        return "n/a"
    s = p_to_stars(p)
    if s == "ns":
        return "ns"
    return f"p<0.0001 {s}" if p < 1e-4 else f"p={p:.2g} {s}"


def save_panel(fig, out_dir, name, formats=("pdf", "jpg"), dpi=300, close=True):
    """
    Save a figure panel to out_dir in the requested formats.

    Parameters
    ----------
    fig      : matplotlib Figure
    out_dir  : str or Path — directory (created if absent)
    name     : str — filename without extension (e.g. "panel_A")
    formats  : tuple of str — default ("pdf", "jpg")
    dpi      : int — raster DPI (default 300)
    close    : bool — call plt.close(fig) after saving (default True)

    Notes
    -----
    Saves with an EXPLICIT full-figure bbox so the PDF/SVG preserves the exact figsize set at
    figure creation time — required for correct physical dimensions in Illustrator.

    figure_style() sets savefig.bbox='tight' as an rcParam. Passing bbox_inches=None does NOT
    override that: matplotlib reads None as "fall back to the rcParam", so panels saved that way
    came out ~6 pt (0.21 cm) short in each dimension. Passing the figure's own Bbox is the only
    way to force the untrimmed size.
    """
    from pathlib import Path
    from matplotlib.transforms import Bbox
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    full = Bbox([[0, 0], list(fig.get_size_inches())])
    for fmt in formats:
        fig.savefig(d / f"{name}.{fmt}", format=fmt, dpi=dpi,
                    bbox_inches=full, pad_inches=0)
    if close:
        plt.close(fig)


def paper_dirs(fig_name, make=True):
    """
    Return ``(PAPER_DIR, SI_DIR)`` for a paper figure.

    Single source of truth for where final panels go, so no notebook builds the path by hand::

        figures/figure_<name>/

    One flat directory per figure, and **both returned paths are that same directory** — main
    and supplementary panels sit side by side, distinguished by filename (``panel_*`` vs
    ``panelSI_*``) rather than by folder. The tuple is kept so every notebook's
    ``PAPER_DIR, SI_DIR = paper_dirs(...)`` unpacking is unchanged.

    (The working repo nests these under ``figures/<ARCH>/paper/figure_<name>/panels{,_SI}``,
    where the ``<ARCH>`` level separates several architectures and ``paper/`` separates final
    panels from throwaway explorations. This repo ships one architecture and no explorations,
    so both levels are dropped.)

    Parameters
    ----------
    fig_name : str
        Figure name, with or without the ``figure_`` prefix: ``'4'``, ``'figure_4'`` and
        ``'figure_4_visual_modulation'`` all resolve sensibly.
    make : bool, default True
        Create the directory.

    Returns
    -------
    (Path, Path)
        The figure's directory, twice — pass either straight to :func:`save_panel`.
    """
    from pathlib import Path

    name = str(fig_name)
    if not name.startswith("figure_"):
        name = f"figure_{name}"

    root = Path(__file__).resolve().parent.parent          # src/ -> repo root
    fig_dir = root / "figures" / name
    if make:
        fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir, fig_dir




def load_neuron_mask(verbose=True):
    """
    Load per-neuron RAW Pearson r from the training summary pkl and return a
    boolean mask of well-predicted neurons.

    Threshold: cfg.NEURON_INCLUSION_R_RAW = 0.15 (keeps 212/223).

    Changed from the smoothed score on 2026-08-11: the smoothed criterion kept
    222/223 and was inert, and the paper reports raw accuracy throughout.

    Returns
    -------
    mask : np.ndarray [N_neurons], dtype bool
        True for neurons with r_corr >= threshold.
    r_corr : np.ndarray [N_neurons], dtype float
        Per-neuron RAW Pearson r values.
    """
    import pickle
    from config import cfg

    p = cfg.summary_path()
    if not p.exists():
        if verbose:
            print(f"[load_neuron_mask] WARNING: summary pkl not found at {p}. "
                  f"Returning all-True mask.")
        # Fallback: try to infer N from unit_info files
        try:
            all_n = []
            for fid in cfg.FILE_IDS:
                ui = dict(np.load(str(cfg.unit_info_dir / f"unit_info_{fid}.npz"),
                                  allow_pickle=True))
                all_n.append(len(ui["exh_inh"]))
            N = sum(all_n)
        except Exception:
            N = 0
        r = np.full(N, np.nan)
        return np.ones(N, dtype=bool), r

    with open(str(p), "rb") as f:
        summary = pickle.load(f)

    r_parts = [summary["correlation_raw"][fid] for fid in cfg.FILE_IDS
               if fid in summary["correlation_raw"]]
    r_corr = np.concatenate(r_parts)
    mask   = r_corr >= cfg.NEURON_INCLUSION_R_RAW

    if verbose:
        print(f"[neuron_mask] RAW r_corr >= {cfg.NEURON_INCLUSION_R_RAW}: "
              f"{mask.sum()}/{len(mask)} neurons "
              f"({100*mask.mean():.1f}%)")
    return mask, r_corr


def perm_test_mean_diff(a, b, n_perm=20000, seed=0):
    """Two-sided permutation test for difference in means (old notebook default)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    obs = b.mean() - a.mean()
    pooled = np.concatenate([a, b])
    n_a = a.size
    # (A first draft here drew TWO independent permutations per iteration and compared the head of
    # one against the tail of the other, which does not preserve the partition and is not a valid
    # permutation statistic. It was overwritten on the next line and so never affected any result;
    # removed 2026-09-22 rather than shipped.)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        stat = perm[n_a:].mean() - perm[:n_a].mean()
        if abs(stat) >= abs(obs):
            count += 1
    return obs, (count + 1) / (n_perm + 1)


def add_sig_bar(ax, x1, x2, y, text, lw=0.8, fontsize=7):
    """Horizontal significance bracket."""
    ax.plot([x1, x2], [y, y], color='k', lw=lw, clip_on=False)
    ax.text((x1+x2)/2, y, text, ha='center', va='bottom', fontsize=fontsize)


def make_savefig(out_fig_path, save_format='jpg', bg_color='white'):
    """Return a savefig function bound to a specific output directory and format."""
    from pathlib import Path
    def savefig(fig, subfolder, panel_name):
        d = Path(out_fig_path) / subfolder
        d.mkdir(parents=True, exist_ok=True)
        transparent = (bg_color == 'none')
        if not transparent:
            fig.patch.set_facecolor(bg_color)
            for ax in fig.axes:
                ax.set_facecolor(bg_color)
        fig.savefig(d / f'{panel_name}.{save_format}',
                    dpi=300, bbox_inches='tight',
                    facecolor=fig.get_facecolor(), transparent=transparent)
        plt.close(fig)
    return savefig


# ═══════════════════════════════════════════════════════════════════════════
# Scatter & histogram (used in Fig 3 and potentially Fig 2)
# ═══════════════════════════════════════════════════════════════════════════

def plot_scatter(vals_a, vals_b, mask, col_a, col_b, label_a, label_b,
                 title='', lim=None, ticks=None, log_scale=False,
                 figsize=None, dpi=300):
    """Scatter: condA (x) vs condB (y) with color-coded axis labels."""
    figure_style(7)
    ok = mask & np.isfinite(vals_a) & np.isfinite(vals_b)
    a, b = vals_a[ok], vals_b[ok]

    if lim is None:
        lim = max(np.percentile(a, 99), np.percentile(b, 99)) * 1.05
    if ticks is None:
        ticks = [0, round(lim/2, 1), round(lim, 1)]
    if figsize is None:
        figsize = (2.8*_cm, 2.8*_cm)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.plot([0, lim], [0, lim], '-', color='0.25', lw=0.8, alpha=0.35, zorder=0)
    # Bake alpha into RGBA so PDF rendering is correct (see matplotlib_figure_optimization note)
    ax.scatter(a, b, s=2, color=(0.05, 0.05, 0.05, 0.18), alpha=1.0,
               linewidths=0, rasterized=True)

    ax.set_xlabel(label_a); ax.xaxis.label.set_color(col_a)
    ax.set_ylabel(label_b); ax.yaxis.label.set_color(col_b)
    if title: ax.set_title(title, fontsize=7)

    if log_scale:
        ax.set_xscale('log'); ax.set_yscale('log')
    else:
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xticks(ticks); ax.set_yticks(ticks)
    sns.despine(ax=ax)
    return fig, ok.sum()


def plot_delta_hist(vals_a, vals_b, mask, color, bins=None, xlabel='',
                    figsize=None, dpi=300):
    """Delta histogram (B − A) with Wilcoxon test and median line."""
    figure_style(6)
    ok = mask & np.isfinite(vals_a) & np.isfinite(vals_b)
    delta = vals_b[ok] - vals_a[ok]

    if bins is None:
        rng = max(abs(np.percentile(delta, 2)), abs(np.percentile(delta, 98))) * 1.2
        bins = np.linspace(-rng, rng, 25)
    if figsize is None:
        figsize = (1.5*_cm, 1.2*_cm)

    _, p = wilcoxon(vals_a[ok], vals_b[ok])
    stars = p_to_stars(p)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.hist(delta, bins=bins, color='0.75', alpha=0.85, edgecolor='k', linewidth=0.3)
    ax.axvline(0, color='0.25', lw=0.8, ls='--', zorder=0)
    ax.axvline(np.median(delta), color=color, lw=1.0, zorder=5)
    ax.set_xlabel(xlabel, fontsize=6)
    ax.set_yticks([])
    ax.set_title(stars, fontsize=6)
    sns.despine(ax=ax, left=True)
    return fig, {'p': p, 'stars': stars, 'median': float(np.median(delta)), 'n': int(ok.sum())}


# ═══════════════════════════════════════════════════════════════════════════
# Example neuron curves (used in both Fig 2 and Fig 3)
# ═══════════════════════════════════════════════════════════════════════════




def plot_example_ori(oris, curves, colors, figsize=None, dpi=300):
    """Plot orientation tuning curves."""
    figure_style(7)
    if figsize is None:
        figsize = (2.25*_cm, 1*_cm)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for y, c in zip(curves, colors):
        ax.plot(oris, y, color=c, lw=1, alpha=0.9)
    ax.set_xlabel('Orientation [deg]'); ax.set_ylabel('FR [Hz]')
    ax.set_xticks([0, 180, 360])
    sns.despine(ax=ax)
    return fig


def plot_example_sf(sf_vals, curves, colors, figsize=None, dpi=300):
    """Plot SF tuning curves with log x-axis."""
    figure_style(7)
    if figsize is None:
        figsize = (2.25*_cm, 1.5*_cm)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for y, c in zip(curves, colors):
        ax.plot(sf_vals, y, color=c, lw=1, alpha=0.9)
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel('Spatial Frequency [cpd]'); ax.set_ylabel('FR [Hz]')
    sns.despine(ax=ax)
    return fig


def plot_example_contrast(contrasts_pct, curves, colors, figsize=None, dpi=300):
    """Plot contrast response curves."""
    figure_style(7)
    if figsize is None:
        figsize = (2.25*_cm, 1*_cm)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for y, c in zip(curves, colors):
        ax.plot(contrasts_pct, y, color=c, lw=1, alpha=0.9)
    ax.set_xlabel('Contrast [%]'); ax.set_ylabel('FR [Hz]')
    sns.despine(ax=ax)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Distribution plots (used in Fig 2)
# ═══════════════════════════════════════════════════════════════════════════

def plot_mirrored_hist(ax, values_top, values_bottom, bins,
                       label_top='BW', label_bottom='NW',
                       color_top=COL_EXC, color_bottom=COL_INH, *,
                       lp_top=None, lp_bottom=None, lp_label='L.P.',
                       n_top=None, n_bottom=None,
                       pct=True, xlabel='', ylabel=None,
                       mean_line=True, median_line=True,
                       title='', stat_test='mwu', show_stars=True, log_x=False, fs=7):
    """
    Axes-level Kerlin-style mirrored histogram of two UNPAIRED populations.

    `values_top` (e.g. BW / broad-waveform, putative excitatory) is drawn
    upward, `values_bottom` (NW / narrow-waveform, putative inhibitory)
    downward, mirrored across y=0. Bars are normalised to percent of each
    population by default (`pct=True`) so unequal n (e.g. 150 BW vs 72 NW)
    are comparable.

    Optional low-pass categorical bar — pass `lp_top` / `lp_bottom` (counts of
    LP cells per population) to draw a mirrored bar one bin-width past the data
    range, separated by an axis-break "//" and labelled `lp_label`. The caller
    passes the *bandpass-only* metric values in `values_*` and the LP counts
    separately, so LP cells are excluded from the MWU test. Normalise the LP
    bar and the histogram to the same per-type total by passing `n_top` /
    `n_bottom` (= total good cells of that type), so bars + LP bar ≈ 100%.

    Significance: Mann-Whitney U (unpaired, two-sided) on `values_top` vs
    `values_bottom`; stars drawn at the top. Returns the p-value.

    Colours default COL_EXC (BW) / COL_INH (NW); user-facing labels default
    BW/NW. All fonts `fs` (7 pt). Distinct from `plot_delta_marginal` (paired Δ).
    """
    vt = np.asarray(values_top, float);    vt = vt[np.isfinite(vt)]
    vb = np.asarray(values_bottom, float); vb = vb[np.isfinite(vb)]
    edges = np.asarray(bins, float)
    ht, _ = np.histogram(vt, bins=edges)
    hb, _ = np.histogram(vb, bins=edges)
    dt = n_top    if n_top    is not None else (len(vt) + (lp_top or 0))
    db = n_bottom if n_bottom is not None else (len(vb) + (lp_bottom or 0))
    st = 100.0 / max(dt, 1) if pct else 1.0
    sb = 100.0 / max(db, 1) if pct else 1.0
    ht = ht * st; hb = hb * sb
    ctr = 0.5 * (edges[:-1] + edges[1:]); w = np.diff(edges)
    ax.bar(ctr,  ht, width=w, color=color_top,    alpha=0.7, lw=0)
    ax.bar(ctr, -hb, width=w, color=color_bottom, alpha=0.7, lw=0)
    ax.axhline(0, color='k', lw=0.5)
    if median_line:
        if len(vt): ax.axvline(np.median(vt), color=color_top,    lw=0.7, ls='--', alpha=0.8)
        if len(vb): ax.axvline(np.median(vb), color=color_bottom, lw=0.7, ls='--', alpha=0.8)
    if mean_line:
        if len(vt): ax.axvline(np.mean(vt), color=color_top,    lw=0.9, ls='-', alpha=0.9)
        if len(vb): ax.axvline(np.mean(vb), color=color_bottom, lw=0.9, ls='-', alpha=0.9)
    if log_x:
        ax.set_xscale('log')
    # ── low-pass categorical bar (mirrored), one bin past the data range ──
    if lp_top is not None and lp_bottom is not None:
        _bw  = float(np.median(w)); _gap = 0.6 * _bw
        _lpx = float(edges[-1]) + _gap + _bw / 2.0
        lp_ht = 100.0 * lp_top    / max(dt, 1) if pct else float(lp_top)
        lp_hb = 100.0 * lp_bottom / max(db, 1) if pct else float(lp_bottom)
        ax.bar([_lpx], [ lp_ht], width=_bw, color=color_top,    alpha=0.7, lw=0)
        ax.bar([_lpx], [-lp_hb], width=_bw, color=color_bottom, alpha=0.7, lw=0)
        _yb = 0.5 * max(ht.max() if ht.size else 1, hb.max() if hb.size else 1, lp_ht, lp_hb, 1.0)
        _xm = float(edges[-1]) + _gap * 0.5; _s = _gap * 0.25
        ax.plot([_xm - _s, _xm], [-_yb, _yb], color='k', lw=0.5, clip_on=False)
        ax.plot([_xm, _xm + _s], [-_yb, _yb], color='k', lw=0.5, clip_on=False)
        _ticks = [t for t in ax.get_xticks() if edges[0] <= t <= edges[-1]] + [_lpx]
        ax.set_xticks(_ticks)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _p: (lp_label if abs(v - _lpx) < 0.4 * _bw else f'{v:g}')))
        ax.set_xlim(edges[0], _lpx + _bw)
    p = np.nan
    if stat_test == 'mwu' and len(vt) > 2 and len(vb) > 2:
        p = mannwhitneyu(vt, vb, alternative='two-sided').pvalue
    if show_stars and np.isfinite(p):
        ax.text(0.5, 0.99, p_to_stars(p), transform=ax.transAxes,
                ha='center', va='top', fontsize=fs, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel if ylabel is not None else ('% of sample' if pct else 'cell count'),
                  fontsize=fs)
    # the lower population is drawn downward, so the tick labels must read as magnitudes
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f'{abs(v):g}'))
    # label each half in its own colour — a legend box would need space this panel does not have
    ax.text(0.015, 0.98, f'{label_top} (n={len(vt)})', transform=ax.transAxes,
            ha='left', va='top', color=color_top, fontsize=fs)
    ax.text(0.015, 0.02, f'{label_bottom} (n={len(vb)})', transform=ax.transAxes,
            ha='left', va='bottom', color=color_bottom, fontsize=fs)
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)
    return p


def plot_violin_pair_ax(ax, values_left, values_right,
                        label_left='BW', label_right='NW',
                        color_left=COL_EXC, color_right=COL_INH, *,
                        ylabel='', title='', stat_test='mwu',
                        show_means=True, central='mean', show_stars=True, fs=7):
    """
    Axes-level unpaired two-population violin (e.g. BW vs NW) with a
    significance bar. Returns the p-value.

    Default test = Mann-Whitney U (unpaired, two-sided), consistent with the
    mirrored-histogram panels; pass `stat_test='perm'` for the two-sample
    permutation test (`perm_test_mean_diff`). Replaces the figure-level
    `plot_violin_exc_inh` (which built its own fig and used the perm test).
    Colours default COL_EXC (BW) / COL_INH (NW); labels default BW/NW. fs=7.
    """
    a = np.asarray(values_left,  float); a = a[np.isfinite(a)]
    b = np.asarray(values_right, float); b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    parts = ax.violinplot([a, b], positions=[1, 2], widths=0.8,
                          showmeans=False, showmedians=False, showextrema=False)
    for body, fc in zip(parts['bodies'], [color_left, color_right]):
        body.set_facecolor(fc); body.set_edgecolor('none'); body.set_alpha(0.7)
    if show_means:
        for x, vs in zip([1, 2], [a, b]):
            _c = (np.mean(vs) if central == 'mean' else
                  np.median(vs) if central == 'median' else
                  np.exp(np.mean(np.log(vs[vs > 0]))) if (vs > 0).any() else np.nan)
            ax.plot([x - 0.15, x + 0.15], [_c] * 2, color='k', lw=0.9, zorder=5)
    if stat_test == 'perm':
        _a, _b = ((np.log(a[a > 0]), np.log(b[b > 0])) if central == 'geomean' else (a, b))
        _, p = perm_test_mean_diff(_a, _b, n_perm=20000, seed=0)
    else:
        p = mannwhitneyu(a, b, alternative='two-sided').pvalue
    if show_stars:
        ymax = max(np.percentile(a, 95), np.percentile(b, 95))
        add_sig_bar(ax, 1.1, 1.9, y=ymax * 1.15, text=p_to_stars(p), fontsize=fs)
    ax.set_xticks([1, 2]); ax.set_xticklabels([label_left, label_right], fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)
    return p


def plot_mean_aligned_curve(aligned_exc, aligned_inh, orientations,
                            col_exc, col_inh, figsize=None, dpi=300):
    """Population-averaged orientation tuning aligned to preferred."""
    figure_style(7)
    if figsize is None:
        figsize = (1.5*_cm, 1*_cm)

    x = np.linspace(-180, 180, len(orientations))
    mean_exc = np.nanmean(aligned_exc, axis=0)
    sem_exc = np.nanstd(aligned_exc, axis=0) / np.sqrt(len(aligned_exc))
    mean_inh = np.nanmean(aligned_inh, axis=0)
    sem_inh = np.nanstd(aligned_inh, axis=0) / np.sqrt(len(aligned_inh))

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.plot(x, mean_exc, color=col_exc, alpha=0.8)
    ax.fill_between(x, mean_exc - sem_exc, mean_exc + sem_exc, color=col_exc, alpha=0.3)
    ax.plot(x, mean_inh, color=col_inh, alpha=0.8)
    ax.fill_between(x, mean_inh - sem_inh, mean_inh + sem_inh, color=col_inh, alpha=0.3)
    ax.set_xlabel('Orientation (° rel. to pref)')
    ax.set_ylabel('Normalized response')
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    sns.despine(ax=ax)
    return fig


def plot_summary_bars(metric_dict, metric_names, metric_labels, mask, cell_type,
                      col_exc, col_inh, figsize=None, dpi=300):
    """Summary bar plot: mean ± SEM for each metric, exc vs inh."""
    from scipy.stats import sem as scipy_sem
    figure_style(7)
    n_metrics = len(metric_names)
    if figsize is None:
        figsize = (1*n_metrics*_cm, 1.55*_cm)

    fig, axs = plt.subplots(1, n_metrics, figsize=figsize, dpi=dpi)
    if n_metrics == 1: axs = [axs]

    stats = {}
    for i, (m, label) in enumerate(zip(metric_names, metric_labels)):
        ax = axs[i]
        vals = np.array(metric_dict[m])[mask]
        ct = cell_type[mask]

        exc_v = np.abs(vals[ct == 1]); exc_v = exc_v[np.isfinite(exc_v)]
        inh_v = np.abs(vals[ct == 0]); inh_v = inh_v[np.isfinite(inh_v)]

        means = [np.nanmean(exc_v), np.nanmean(inh_v)]
        errs = [scipy_sem(exc_v, nan_policy='omit'), scipy_sem(inh_v, nan_policy='omit')]

        ax.bar([0, 1], means, yerr=errs, color=[col_exc, col_inh],
               edgecolor='black', capsize=3, width=0.6, alpha=0.8)

        if len(exc_v) > 3 and len(inh_v) > 3:
            p = mannwhitneyu(exc_v, inh_v, alternative='two-sided').pvalue
            star = p_to_stars(p)
        else:
            p, star = np.nan, 'ns'

        ymax = max(means) + max(errs) * 2
        ax.plot([0, 1], [ymax, ymax], color='k', lw=0.8)
        ax.text(0.5, ymax * 1.05, star, ha='center', va='bottom', fontsize=7)

        ax.set_xticks([0, 1]); ax.set_xticklabels(['E', 'I'], fontsize=6)
        ax.set_ylabel(label, fontsize=6)
        sns.despine(ax=ax)
        stats[m] = {'p': p, 'stars': star}

    plt.tight_layout()
    return fig, stats




# ─── Behavioral state comparison helpers ──────────────────────────────────────

def paired_state_delta(x, y):
    """
    Paired difference between two behavioural states, and its signed-rank p.

    Returns ``(p, delta)`` where ``delta = y - x`` over the neurons finite in BOTH arrays, and
    ``p`` is a paired Wilcoxon against zero (NaN below 10 pairs). Mask excluded neurons by
    passing NaN, as the Figure-4 panels do.

    Exists so a scatter panel and its companion delta-histogram panel can each be self-contained:
    both read the same precomputed values from the data cell instead of the delta cell depending
    on the scatter cell's return values. :func:`plot_state_scatter_ax` uses it internally, so
    there is exactly one implementation.
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    delta = y[ok] - x[ok]
    p = wilcoxon(delta).pvalue if len(delta) >= 10 else np.nan
    return p, delta


def plot_state_scatter_ax(ax, x, y, col_comp, col_base='#777777',
                           xlabel='', ylabel='', title='',
                           ms=3, alpha=0.75, clip_pct=99, unity=True, fs=7,lim=None):
    """
    Axes-level scatter comparing two behavioral states.

    x = baseline values, y = comparison-state values.
    Draws a unity diagonal.  Returns (p_wilcoxon, delta_array) where
    delta = y[ok] - x[ok] and p_wilcoxon comes from a paired Wilcoxon test.

    Standalone-panel styling (merged 2026-05-28): all fonts = 7pt, MaxNLocator
    "nice" ticks (steps 1/2/5/10), alpha 0.75. Used by figure4_visual_modulation.

    Parameters
    ----------
    ax        : matplotlib Axes
    x, y      : 1-D arrays (same length); NaNs ignored
    col_comp  : colour for y-axis label and scatter highlights
    col_base  : scatter dot colour (default grey)
    xlabel / ylabel / title : axis labels
    ms        : marker size (points); dot area = ms (small, for dense scatters)
    alpha     : scatter transparency
    clip_pct  : percentile used to set equal x/y limits (avoids outlier stretch)
    unity     : draw y=x dashed diagonal
    fs        : font size (pt) for labels/ticks/title (default 7)
    """
    ok = np.isfinite(x) & np.isfinite(y)
    ax.scatter(x[ok], y[ok], s=ms, c=col_base, alpha=alpha, lw=0,
               rasterized=True, zorder=2)
    if lim is None:
        lim = float(np.percentile(np.concatenate([x[ok], y[ok]]), clip_pct)) * 1.08
    lim = max(lim, 1e-3)
    if unity:
        ax.plot([0, lim], [0, lim], color='#cccccc', lw=0.7, ls='--', zorder=0)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    # "Nice" ticks: at most 3 round values (1/2/5/10 steps), no outlier stretch
    _tl = mticker.MaxNLocator(nbins=3, steps=[1, 2, 5, 10], min_n_ticks=2)
    _ticks = _tl.tick_values(0, lim)
    _ticks = _ticks[(_ticks >= 0) & (_ticks <= lim * 1.005)]
    ax.set_xticks(_ticks)
    ax.set_yticks(_ticks)
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs, color=col_comp)
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)
    return paired_state_delta(x, y)   # single implementation, shared with the delta panels


def plot_preferred_orientation_scatter_ax(ax, theta_base, theta_comp, col_comp,
                                          col_base='#777777', xlabel='', ylabel='',
                                          title='', mod=180.0, ms=3, alpha=0.75,
                                          unity=True, fs=7):
    """
    Axes-level preferred-orientation STABILITY scatter, with circular wrapping
    handled internally (orientations mod `mod`, default 180°).

    x = baseline preferred orientation θ_base (raw, 0–mod°).
    y = θ_base + Δ, where Δ is θ_comp's signed circular shift relative to θ_base,
        wrapped to ±mod/2:  Δ = ((θ_comp − θ_base + mod/2) % mod) − mod/2.
    So a neuron at (175°, 5°) plots as a +10° shift just above the diagonal —
    NOT a 170° drop. Stable neurons hug the unity line. Panel cells pass the raw
    `pref_ori_continuous` arrays; no wrapping logic leaks into the notebook.

    The wrap matches the Figure-4 survey (`behavioral_modulation_survey.md`;
    `survey_core.py:63`) so the companion Δ histogram reconciles with the survey's
    median|Δ| / %-within-30° numbers.

    Returns (p_wilcoxon, delta): p = paired Wilcoxon signed-rank of Δ vs 0 (tests
    a systematic rotation; same test the survey reports). `delta` is the wrapped
    signed shift array — feed it straight into `plot_delta_marginal` for the
    `_delta` companion panel.

    Parameters mirror `plot_state_scatter_ax` (col_comp / col_base / xlabel /
    ylabel / title / ms / alpha / unity / fs); all fonts 7pt.
    """
    tb = np.asarray(theta_base, float); tc = np.asarray(theta_comp, float)
    ok = np.isfinite(tb) & np.isfinite(tc)
    half = mod / 2.0
    delta = ((tc[ok] - tb[ok] + half) % mod) - half   # signed circular Δ, ±mod/2
    x = tb[ok]; y = x + delta                          # comparison unwrapped vs baseline
    ax.scatter(x, y, s=ms, c=col_base, alpha=alpha, lw=0, rasterized=True, zorder=2)
    # square frame on the orientation domain; widen only if the unwrap pushes
    # an edge neuron's point outside [0, mod] (keeps every point visible)
    # Fixed orientation domain [0, mod] with sparse ticks (figure-skill: 3-4 ticks).
    # Edge-wrapped points (e.g. 178°+5° → 183°) are clipped to the frame — rare,
    # and they are unwrap artifacts of stable neurons; keeping a clean 0-mod axis wins.
    lo, hi = 0.0, mod
    if unity:
        ax.plot([lo, hi], [lo, hi], color='#cccccc', lw=0.7, ls='--', zorder=0)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    _ticks = [0.0, mod / 2.0, mod]                     # 3 ticks (e.g. 0/90/180)
    ax.set_xticks(_ticks); ax.set_yticks(_ticks)
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs, color=col_comp)
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)
    p = wilcoxon(delta).pvalue if len(delta) >= 10 else np.nan
    return p, delta


def plot_two_state_tuning_curve(ax, x, y_state1, y_state2,
                                state1_label='', state2_label='',
                                col_state1=COL_STATIONARY, col_state2=COL_LOCOMOTION,
                                sem_state1=None, sem_state2=None, *,
                                xlabel='', ylabel='FR [Hz]',
                                log_x=False, onset_line=None,
                                lw=1.0, alpha=0.9, legend=True, fs=7):
    """
    Axes-level: two behavioral-state tuning/PSTH curves overlaid, optional SEM bands.

    Serves the single-neuron example panels: orientation tuning (x = degrees),
    SF tuning (log_x=True, x = cpd), and PSTH (onset_line = t0). All fonts 7pt.
    Generalises the old inline `plot_state_traces` to the explicit two-state pair
    with SEM, matching the plot_utils axes-level convention.

    Parameters
    ----------
    ax                        : matplotlib Axes
    x                         : 1-D shared x array (deg / cpd / time)
    y_state1, y_state2        : 1-D response arrays (e.g. stationary, running)
    state1_label, state2_label: legend labels
    col_state1, col_state2    : line colours (default stationary/locomotion)
    sem_state1, sem_state2    : optional 1-D SEM arrays → shaded ±SEM bands
    xlabel / ylabel           : axis labels
    log_x                     : log x-scale (SF panels)
    onset_line                : optional x for a dashed onset marker (PSTH)
    lw, alpha, legend, fs     : line width / alpha / show legend / font size
    """
    # Thin wrapper over the N-state plotter (keeps Figure-3 call sites unchanged).
    plot_multi_state_tuning_curve(
        ax, x, [y_state1, y_state2], [state1_label, state2_label],
        [col_state1, col_state2], sems=[sem_state1, sem_state2],
        xlabel=xlabel, ylabel=ylabel, log_x=log_x, onset_line=onset_line,
        lw=lw, alpha=alpha, legend=legend, fs=fs)


def plot_multi_state_tuning_curve(ax, x, ys, labels, colors, sems=None, *,
                                  xlabel='', ylabel='FR [Hz]',
                                  log_x=False, onset_line=None,
                                  lw=1.0, alpha=0.9, legend=True, fs=7):
    """
    Axes-level: N behavioral-state tuning/PSTH curves overlaid, optional SEM bands.

    Generalises `plot_two_state_tuning_curve` to an arbitrary number of states (e.g.
    the matched-baseline 3-state example panels: ground / running / high-arousal).
    Serves orientation tuning (x = degrees), SF tuning (log_x=True, x = cpd), and PSTH
    (onset_line = t0). All fonts `fs`pt.

    Parameters
    ----------
    ax       : matplotlib Axes
    x        : 1-D shared x array (deg / cpd / time)
    ys       : list of 1-D response arrays, one per state
    labels   : list of legend labels (same length as ys)
    colors   : list of line colours (same length as ys)
    sems     : optional list of 1-D SEM arrays (or None entries) → shaded ±SEM bands
    xlabel / ylabel : axis labels
    log_x    : log x-scale (SF panels)
    onset_line : optional x for a dashed onset marker (PSTH)
    lw, alpha, legend, fs : line width / alpha / show legend / font size
    """
    if sems is None:
        sems = [None] * len(ys)
    any_label = False
    for y, sem, col, lbl in zip(ys, sems, colors, labels):
        ax.plot(x, y, color=col, lw=lw, alpha=alpha, label=(lbl or None))
        any_label = any_label or bool(lbl)
        if sem is not None:
            ax.fill_between(x, np.asarray(y) - np.asarray(sem),
                            np.asarray(y) + np.asarray(sem),
                            color=col, alpha=0.25, lw=0, zorder=1)
    if onset_line is not None:
        ax.axvline(onset_line, color='#aaaaaa', lw=0.6, ls='--', zorder=0)
    if log_x:
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    ax.tick_params(labelsize=fs)
    if legend and any_label:
        ax.legend(fontsize=fs, frameon=False, handlelength=1.0)
    sns.despine(ax=ax)


def plot_2x2_corner_ax(ax, medians, p_interaction=None, *, additive_pred=None,
                       labels=('G', 'L', 'P', 'B'),
                       colors=(COL_STATIONARY, COL_LOCOMOTION, '#7B5EA7', '#555555'),
                       ylabel='', title='', fs=7):
    """
    Axes-level: the four matched-baseline 2×2 corner medians (G, L, P, B) as points,
    with an optional additive-prediction ghost for B and an interaction-stars annotation.

    G = ground (stationary + low pupil), L = +locomotion, P = +pupil/arousal, B = both.
    `additive_pred` (if given) is the additive expectation for B = G + (L−G) + (P−G);
    drawn as a hollow grey marker so super-/sub-additivity is visible against the
    observed B. `p_interaction` → significance stars above B.

    Parameters
    ----------
    ax            : matplotlib Axes
    medians       : length-4 sequence [G, L, P, B] corner medians (same metric units)
    p_interaction : optional p-value of the interaction (B vs additive) → stars
    additive_pred : optional additive prediction for B (single value)
    labels/colors : per-corner labels / colours (len 4)
    ylabel/title/fs
    """
    xpos = np.arange(4)
    for xi, (m, col) in enumerate(zip(medians, colors)):
        ax.scatter([xi], [m], s=28, c=col, zorder=3, edgecolor='none')
    if additive_pred is not None:
        ax.scatter([3], [additive_pred], s=30, facecolors='none',
                   edgecolors='#999999', lw=0.9, zorder=2, label='additive')
        ax.plot([3, 3], [additive_pred, medians[3]], color='#999999', lw=0.6, ls=':', zorder=1)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontsize=fs)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel(ylabel, fontsize=fs)
    if title:
        ax.set_title(title, fontsize=fs)
    if p_interaction is not None:
        ymax = max(medians + ([additive_pred] if additive_pred is not None else []))
        ax.text(3, ymax, p_to_stars(p_interaction), ha='center', va='bottom',
                fontsize=fs, fontweight='bold')
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)


def plot_delta_marginal(ax, delta, p=None, *, xlabel='', bins=10, ref=0.0,
                        color='#888888', outline=True, fs=7):
    """
    Axes-level histogram of paired differences — the SEPARATE companion Δ panel
    (per Figure-4 decision D4: `panel_<name>_delta`). All fonts 7pt.

    Distinct from `plot_delta_inset`, which overlays a rotated histogram on the
    scatter; this is a standalone side panel for Illustrator composition.

    Parameters
    ----------
    ax     : matplotlib Axes
    delta  : 1-D array of paired differences (NaNs ignored)
    p      : optional Wilcoxon p-value → significance stars above ref
    xlabel : Δ label — rendered as the panel TITLE (top), not an x-axis label
    bins   : int → that many equal bars across the visible window (ref ± half);
             or an explicit sequence of bin edges
    ref    : reference line position (default 0); x-limits symmetric about it
    color  : bar colour
    outline: True → thin BLACK bar edges (matching Figure 2's histograms); False → flush bars
    fs     : font size (pt)
    """
    d = np.asarray(delta, dtype=float)
    d = d[np.isfinite(d)]
    half = max(float(np.percentile(np.abs(d - ref), 99)) * 1.15, 1e-6)
    # An INT `bins` is spread over the VISIBLE window, not over the data range. Binning over the
    # data range made the panels look different from one another: a distribution with a long tail
    # put nearly all its mass in one or two bars and left the rest as bare black edge lines, while
    # a compact one filled every bar. Same bin count now means the same bar width on screen in
    # every delta panel. Values beyond the window fall outside the outermost edges and are not
    # drawn — they were already off-screen under the old code, so nothing visible is lost.
    if np.isscalar(bins):
        bins = np.linspace(ref - half, ref + half, int(bins) + 1)
    ax.hist(d, bins=bins, color=color, alpha=0.85,
            lw=(0.6 if outline else 0.0), edgecolor=('black' if outline else None))
    ax.axvline(ref, color='k', lw=0.6, ls='--', alpha=0.6)
    ax.set_xlim(ref - half, ref + half)
    # symmetric, mirror-image ticks about `ref` so the panel drops cleanly into
    # a scatter corner (same negative/positive ticks and identical x-range).
    _pos = [t for t in mticker.MaxNLocator(nbins=2, steps=[1, 2, 2.5, 5, 10]
                                           ).tick_values(0.0, half) if 0 < t <= half]
    _ticks = sorted({ref} | {ref + t for t in _pos} | {ref - t for t in _pos})
    ax.set_xticks(_ticks)
    # The reference tick keeps its mark but loses its label: the dashed line already marks zero,
    # and dropping the label gives the two neighbouring numbers room in a small panel.
    ax.set_xticklabels(['' if np.isclose(t, ref) else f'{t:g}' for t in _ticks])
    if p is not None:
        ymax = ax.get_ylim()[1]
        ax.text(ref, ymax * 1.4, p_to_stars(p), ha='center', va='top',
                fontsize=fs, fontweight='bold', color='k')
    # Δ label goes on TOP as a title (figure convention), not as an x-axis label.
    if xlabel:
        ax.set_title(xlabel, fontsize=fs)
    ax.set_ylabel('# neurons', fontsize=fs)
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)


def plot_delta_inset(ax, delta, col_comp, ylabel='Δ', bins=18,
                     col_neg='#aaaaaa', sig_text=''):
    """
    Draw a 45°-rotated histogram directly on the scatter axes (in data coords).

    The histogram is rendered as parallelogram Polygon patches aligned with the
    identity diagonal y = x.  Delta = 0 sits on the identity line; positive
    delta bars appear above the diagonal (y > x region), negative below.
    Count bars grow along the (1,1) direction (toward upper-right corner).

    This gives an intuitive read alongside the scatter: shifts visible in the
    scatter cloud are mirrored in the histogram's displacement from zero.

    Parameters
    ----------
    ax        : parent Axes — must already have xlim / ylim set (call after
                plot_state_scatter_ax)
    delta     : 1-D array of difference values (NaNs ignored)
    col_comp  : colour for positive bars and median tick
    ylabel    : not used (kept for API compatibility)
    bins      : number of histogram bins
    col_neg   : colour for negative bars (default grey)
    sig_text  : significance stars text placed near the histogram (e.g. '****')

    Returns
    -------
    None  (patches added directly to parent axes)
    """
    from matplotlib.patches import Polygon as MPoly
    ok = np.isfinite(delta)
    d = delta[ok]
    if len(d) < 5:
        return None

    sq2 = np.sqrt(2.0)
    vmax = max(float(np.percentile(np.abs(d), 97)), 1e-6)   # 97th pct reduces outlier stretch
    edges = np.linspace(-vmax, vmax, bins + 1)
    ctrs  = 0.5 * (edges[:-1] + edges[1:])
    bw    = float(np.diff(edges)[0])
    cnts, _ = np.histogram(d, bins=edges)

    # Anchor on identity line — pushed toward upper-right corner to avoid scatter overlap
    lim  = float(ax.get_xlim()[1])
    t0   = lim * 0.72                        # anchor (t0, t0) is on identity
    # Height of tallest bar = 20% of lim
    scale = (lim * 0.20) / max(int(cnts.max()), 1)

    for ctr, cnt in zip(ctrs, cnts):
        if cnt == 0:
            continue
        clr   = col_comp if ctr > 0 else col_neg
        d_lo  = ctr - bw / 2
        d_hi  = ctr + bw / 2
        h     = cnt * scale           # bar length along (1,1)/√2 direction

        # Four corners of the parallelogram bar (data coordinates)
        # Edges span [d_lo, d_hi] perpendicular to diagonal; bar grows in (1,1) dir
        P = np.array([
            [t0 - d_lo / 2,           t0 + d_lo / 2          ],  # P1
            [t0 - d_hi / 2,           t0 + d_hi / 2          ],  # P2
            [t0 - d_hi / 2 + h / sq2, t0 + d_hi / 2 + h / sq2],  # P3
            [t0 - d_lo / 2 + h / sq2, t0 + d_lo / 2 + h / sq2],  # P4
        ])
        patch = MPoly(P, facecolor=clr, edgecolor='none', alpha=0.82, zorder=4)
        ax.add_patch(patch)

    # Zero-baseline: short dashed segment on the identity line at histogram location
    half_span = vmax * 1.05 / 2
    ax.plot([t0 - half_span / 2, t0 + half_span / 2],
            [t0 - half_span / 2, t0 + half_span / 2],
            color='#555555', lw=0.55, ls='--', zorder=5, clip_on=True)

    # Median tick: short perpendicular line at the median delta position
    med   = float(np.median(d))
    x_med = t0 - med / 2
    y_med = t0 + med / 2
    tick  = 0.022 * lim
    ax.plot([x_med + tick / sq2, x_med - tick / sq2],
            [y_med - tick / sq2, y_med + tick / sq2],
            color=col_comp, lw=1.2, zorder=6, clip_on=True)

    # Significance label near the top of the histogram
    if sig_text:
        ax.text(t0 + 0.02 * lim, t0 + 0.18 * lim, sig_text,
                ha='left', va='bottom', fontsize=4.5,
                color=col_comp, fontweight='bold', zorder=7,
                transform=ax.transData)

    return None


def plot_gain_violin_ax(ax, data_groups, labels, colors,
                         ylabel='Gain (run/stat)', title='',
                         ref_line=1.0, p_pairs=None):
    """
    Violin plot for comparing a quantity (e.g. gain) across groups.

    Parameters
    ----------
    ax           : matplotlib Axes
    data_groups  : list of 1-D arrays (one per group)
    labels       : list of str — x-tick labels
    colors       : list of colour strings (one per group)
    ylabel       : y-axis label
    title        : axes title
    ref_line     : y value for a horizontal reference line (None to skip)
    p_pairs      : list of (i, j, p) tuples for significance brackets
                   between group i and j (0-indexed)
    """
    positions = list(range(1, len(data_groups) + 1))
    clean = [np.array(g)[np.isfinite(np.array(g))] for g in data_groups]
    valid = [(pos, g, col) for pos, g, col in zip(positions, clean, colors)
             if len(g) >= 3]
    if not valid:
        return
    vpos, vdata, vcols = zip(*valid)
    # Normalize violin width so each violin occupies the same physical fraction of
    # the axes regardless of how many groups are shown (2 groups → widths=0.60;
    # 3 groups → widths=0.90; always 30% of the axis data range).
    n_v = len(vpos)
    ax.set_xlim(0.5, n_v + 0.5)          # data range = n_v
    _violin_width = 0.30 * n_v            # 30 % of axis width per violin
    parts = ax.violinplot(list(vdata), positions=list(vpos), widths=_violin_width,
                           showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(parts['bodies'], vcols):
        body.set_facecolor(col)
        body.set_edgecolor('none')
        body.set_alpha(0.7)
    _med_hw = _violin_width * 0.40   # median line = 80% of violin half-width
    for x_pos, g in zip(vpos, vdata):
        ax.plot([x_pos - _med_hw, x_pos + _med_hw],
                [float(np.median(g))] * 2, color='k', lw=1.2, zorder=5)
    if ref_line is not None:
        ax.axhline(ref_line, color='#cccccc', lw=0.7, ls='--', zorder=0)
    ax.set_xticks(list(vpos))
    ax.set_xticklabels([labels[i - 1] for i in vpos], fontsize=5)
    ax.set_ylabel(ylabel, fontsize=6)
    if title:
        ax.set_title(title, fontsize=6)
    ax.tick_params(labelsize=5)
    sns.despine(ax=ax)
    if p_pairs:
        ymax = ax.get_ylim()[1]
        for (i, j, p) in p_pairs:
            add_sig_bar(ax, positions[i], positions[j],
                        y=ymax * 1.05, text=p_to_stars(p))


def plot_bw_hist_with_lp(bw_exc, bw_inh, lp_exc_count, lp_inh_count,
                          n_exc_total, n_inh_total, col_exc, col_inh,
                          figsize=None, dpi=300):
    """BW histogram (% of sample) with separate LP bar, matching old notebook."""
    figure_style(7)
    if figsize is None:
        figsize = (2.5*_cm, 2.5*_cm)

    BW_MAX = 6.0
    BIN_WIDTH = 0.25
    bins = np.arange(0, BW_MAX + BIN_WIDTH, BIN_WIDTH)

    hist_exc, edges = np.histogram(bw_exc, bins=bins)
    hist_inh, _ = np.histogram(bw_inh, bins=bins)

    hist_exc = 100 * hist_exc / max(1, n_exc_total)
    hist_inh = 100 * hist_inh / max(1, n_inh_total)

    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.bar(centers, hist_exc, width=BIN_WIDTH, color=col_exc, edgecolor='none', alpha=0.7)
    ax.bar(centers, -hist_inh, width=BIN_WIDTH, color=col_inh, edgecolor='none', alpha=0.7)

    # LP bar (separate, far right)
    lp_x = BW_MAX + 0.8
    ax.bar(lp_x, 100 * lp_exc_count / max(1, n_exc_total),
           width=0.5, color=col_exc, edgecolor='none', alpha=0.7)
    ax.bar(lp_x, -100 * lp_inh_count / max(1, n_inh_total),
           width=0.5, color=col_inh, edgecolor='none', alpha=0.7)

    # Break marks
    ax.plot([6.1, 6.3], [-1.5, 1.5], 'k', linewidth=0.5)
    ax.plot([6.2, 6.4], [-1.5, 1.5], 'k', linewidth=0.5)

    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlim(1.5, lp_x + 0.6)
    ax.set_ylim(-20, 20)
    ax.set_yticks([-20, 0, 20])
    ax.set_xticks([2, 3, 4, 5, lp_x])
    ax.set_xticklabels(['2', '3', '4', '5', 'L.P.'])
    ax.set_xlabel('SF bandwidth (octaves)')
    ax.set_ylabel('% of sample')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Allen RSA panel plotters (axes-level)
# ══════════════════════════════════════════════════════════════════════════════

def plot_response_heatmap_ax(ax, resp, *, bin_size_s=None, smooth_sigma=3, vmax=3.0,
                             sort=True, xlabel='Time (s)', ylabel='', title='',
                             show_yticks=True, fs=7):
    """
    Axes-level population-response heatmap: neurons × time bins, z-scored per row, optionally
    Gaussian-smoothed along time and sorted by peak time. Figure 5 panel B (Allen / twin).

    resp : [n_neurons, n_bins]. `bin_size_s` sets the x-extent in seconds (else bin index).
    """
    X = np.asarray(resp, float)
    Z = (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-6)
    if smooth_sigma:
        Z = gaussian_filter1d(Z, sigma=smooth_sigma, axis=1)
    if sort:
        Z = Z[np.argsort(np.argmax(Z, axis=1))]
    N = Z.shape[0]
    t1 = Z.shape[1] * bin_size_s if bin_size_s else Z.shape[1]
    ax.imshow(Z, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto',
              interpolation='nearest', extent=[0, t1, N, 0])
    ax.set_xlim(0, t1); ax.set_ylim(N, 0)
    _sparse_ticks(ax, y=False)  # time axis: 3-4 ticks; y is set explicitly below
    if show_yticks:
        ax.set_yticks([0, N // 2, N]); ax.set_yticklabels(['0', str(N // 2), str(N)], fontsize=fs)
    else:
        ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_ylabel(ylabel, fontsize=fs)
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs); sns.despine(ax=ax)


def add_scale_bar(ax, length, label, *, axis="y", x=1.01, y=0.0, color="black",
                  lw=1.2, fs=7, pad=0.012):
    """
    Draw a scale bar in AXES-FRACTION x, DATA y (for ``axis='y'``), replacing a y-axis.

    Used by Figure 1B, where stacked behavioural traces carry no axes at all: one bar per unit
    family (e.g. 40 deg shared by the four head/eye traces, 5 cm/s for speed, 5 px for pupil).
    For a shared bar to be honest, every trace it covers must be drawn at the SAME data-units
    per cm — centre each on its own median with an identical y-span.

    Parameters
    ----------
    length : float
        Bar length in DATA units of ``ax``.
    label : str
        Text drawn beside the bar, e.g. "40 deg".
    x : float
        Horizontal position in axes fraction (1.01 = just outside the right edge).
    y : float
        Bottom of the bar, in data units.
    """
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    ax.plot([x, x], [y, y + length], transform=tr, color=color, lw=lw,
            solid_capstyle="butt", clip_on=False)
    ax.text(x + pad, y + length / 2, label, transform=tr, rotation=90,
            ha="left", va="center", fontsize=fs, color=color, clip_on=False)


def plot_model_forest_ax(ax, values, labels, colors, *, ref=0.0, xlabel='',
                         ms=4, lw=1.8, dot_ms=1.6, fs=7):
    """
    Axes-level forest over INDEPENDENTLY TRAINED MODELS, one row per group.

    Each row shows the individual model values as points on a line below the row, and the mean
    with a t-based 95% confidence interval on the row itself, with significance stars from a
    one-sample t-test against `ref`.

    Distinct from :func:`plot_forest_ax`, which summarises neurons within a single model. The
    two answer different questions: that one asks whether neurons shift consistently in this
    network, this one asks whether the effect is a property of the training recipe. For a
    deterministic model with a few hundred neurons the first flags shifts far smaller than the
    spread the same variable shows across training runs, which is why the cross-variable panels
    use this one.

    The marker and the test describe the SAME quantity (both the mean), per the convention used
    by the histogram panels: a rank test beside a mean marker would be internally inconsistent.

    values : list of 1-D arrays, one per group — the per-model effect sizes.
    Returns a list of (mean, lo, hi, p), one per group, so the caller can report the numbers.
    """
    from scipy.stats import ttest_1samp, t as _t
    n = len(labels)
    ys = np.arange(n)[::-1]
    out = []
    for i, (v, c) in enumerate(zip(values, colors)):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        m = float(v.mean())
        h = float(_t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))
        p = float(ttest_1samp(v, ref).pvalue)
        ax.plot(v, np.full(v.size, ys[i] - 0.28), 'o', ms=dot_ms, color=c,
                alpha=0.45, mew=0, zorder=1)
        ax.plot([m - h, m + h], [ys[i]] * 2, '-', color=c, lw=lw, zorder=2)
        ax.plot(m, ys[i], 'o', ms=ms, color=c, mec='k', mew=0.5, zorder=4)
        ax.text(m, ys[i] + 0.10, p_to_stars(p), ha='center', va='bottom',
                fontweight='bold', fontsize=fs)
        out.append((m, m - h, m + h, p))
    ax.axvline(ref, color='k', lw=0.6, ls='--', alpha=0.6)
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    ax.set_ylim(-0.75, n - 0.15)
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.tick_params(labelsize=fs)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    return out


def plot_forest_ax(ax, medians, los, his, ps, labels, colors, *,
                   ref=0.0, xlabel='', title='', ms=4, lw=1.5, fs=7):
    """
    Axes-level forest plot: one row per group, median dot with a CI whisker and a significance
    star. Rows are drawn top-to-bottom in the order given.

    Figure 4I/4J (evoked gain and high-SF redistribution across the six behavioural variables).
    Axes-level by design: the caller owns the figure and the save, so one-panel-per-cell holds
    and the notebook's lint can see the panel name as a literal.

    medians, los, his, ps : sequences of equal length, one entry per group.
    """
    n = len(labels)
    ys = np.arange(n)[::-1]
    for i in range(n):
        ax.plot([los[i], his[i]], [ys[i]] * 2, '-', color=colors[i], lw=lw)
        ax.plot(medians[i], ys[i], 'o', color=colors[i], ms=ms)
        ax.text(his[i], ys[i], ' ' + p_to_stars(ps[i]), va='center', fontsize=fs)
    ax.axvline(ref, color='k', lw=0.5, ls=':')
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel(xlabel, fontsize=fs)
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)


def plot_population_raster_ax(ax, counts, *, dt, style="heatmap", sort="rate",
                              vmax_count=None, vmax_pct=98, dot_size=1.2, dot_color="black",
                              xlabel="Time (s)", ylabel="neuron", show_yticks=True, fs=7):
    """
    Axes-level population activity over a continuous recording window (Figure 1B).

    The Niell data is binned spike COUNTS (48 ms bins), not spike times, so a classical dot-per-
    spike raster is not available. Two honest renderings are offered:

    ``style="heatmap"``
        neurons x time image, darkness = spike count in that bin. Greyscale, with the colour
        ceiling clipped at a low percentile (``vmax_pct``) so that a handful of very active bins
        do not darken the whole panel.
    ``style="dots"``
        one small marker per non-empty bin, area scaled by count. Reads as a familiar raster;
        note in the caption that markers are 48 ms bins, not individual spikes.

    Parameters
    ----------
    counts : array [n_neurons, n_bins]
        Spike counts per bin.
    dt : float
        Bin width in seconds; sets the time axis extent.
    sort : {"rate", None}
        "rate" orders neurons by mean firing rate (quietest at the top), which makes population
        structure legible without the peak-time re-sorting used for stimulus-locked averages.
    vmax_count : float, optional
        Explicit colour/size ceiling. Overrides ``vmax_pct``.
    """
    X = np.asarray(counts, float)
    if sort == "rate":
        X = X[np.argsort(X.mean(1))]
    N, nb = X.shape
    t1 = nb * dt
    nz = X[X > 0]
    vmax = vmax_count if vmax_count is not None else (
        np.percentile(nz, vmax_pct) if nz.size else 1.0)
    vmax = max(float(vmax), 1.0)

    if style == "heatmap":
        ax.imshow(X, cmap="Greys", vmin=0, vmax=vmax, aspect="auto",
                  interpolation="nearest", extent=[0, t1, N, 0], rasterized=True)
    elif style == "dots":
        ii, jj = np.nonzero(X)
        w = np.clip(X[ii, jj] / vmax, 0.0, 1.0)
        ax.scatter(jj * dt, ii + 0.5, s=dot_size * (0.4 + 1.2 * w), c=dot_color,
                   marker="s", linewidths=0, alpha=0.85, rasterized=True)
        ax.set_xlim(0, t1)
    else:
        raise ValueError(f"unknown style {style!r}; use 'heatmap' or 'dots'")

    ax.set_ylim(N, 0)
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_ylabel(ylabel, fontsize=fs)
    if show_yticks:
        ax.set_yticks([0, N]); ax.set_yticklabels(["0", str(N)], fontsize=fs)
    else:
        ax.set_yticks([])
    ax.tick_params(labelsize=fs)
    sns.despine(ax=ax)


def _rank_transform_rdm(rdm):
    """Percentile-transform a square RDM: off-diagonal dissimilarities → their rank scaled to
    [0, 1] (diagonal stays 0). Matches the rank-based RSA (Spearman of the RDM upper triangles)
    and the canonical two-RDM display convention (Kriegeskorte 2008; Nili 2014; rsatoolbox
    rank_transform), so visual comparison is commensurable with the statistical comparison."""
    D = np.asarray(rdm, float)
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    r = rankdata(D[iu])
    r = (r - 1) / (len(r) - 1) if len(r) > 1 else r
    out = np.zeros_like(D)
    out[iu] = r
    out[(iu[1], iu[0])] = r  # mirror to the lower triangle
    return out


def plot_rdm_ax(ax, rdm, *, title='', cmap='magma', vmin=0.0, vmax=None, cbar=False,
                rank_transform=False, fs=7):
    """
    Axes-level representational dissimilarity matrix (RDM) heatmap — square correlation-distance
    matrix (∈ [0, 2]). Figure 5 panel B. `rdm` is precomputed (see analysis_rsa.compute_correlation_rdm).
    rank_transform=True → percentile-transform the RDM to a shared [0, 1] scale (see
    _rank_transform_rdm); use this when comparing two RDMs side by side so both share one colorbar.
    Returns the image handle (for an external colorbar if wanted).
    """
    D = np.asarray(rdm, float)
    if rank_transform:
        D = _rank_transform_rdm(D); vmin, vmax = 0.0, 1.0
    im = ax.imshow(D, cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect='equal', interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=fs)
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=fs - 1)
    return im


def plot_rsa_swarm_ax(ax, groups, labels, colors, *, noise_ceiling=None, nc_percent_group=None,
                      sig_pairs=None, equivalence=None, ylabel='RSA  (Spearman r)', title='',
                      jitter=0.16, seed=42, fs=7):
    """
    Axes-level grouped RSA swarm: each group is a jittered dot cloud + a mean±SD marker at its
    x-position. Figure 5 panel C.

    noise_ceiling : (cv, inclusive) bounds → shaded band spanning min→max + "noise ceiling" label.
                The cross-validated (leave-one-out) bound `noise_ceiling[0]` is the canonical
                denominator for the "% NC" annotation; the inclusive bound is the inflated
                upper estimate (see pipeline/allen_rsa.py: noise_ceiling_upper holds the cv value).
    nc_percent_group : group whose mean is annotated as "{mean / cv:.0%} NC" — either the group's
                label (looked up in `labels`) or its integer index. Requires `noise_ceiling`.
    sig_pairs : list of (x1, x2, y, text) significance brackets (caller pre-formats text, e.g.
                via p_to_stars) — y in data coords, so the caller controls vertical stacking.
    equivalence : (x1, x2, y, text) — a plain connector plus caption, for a pair whose claim is
                EQUIVALENCE rather than difference. Drawn deliberately WITHOUT stars and without
                "ns": a non-significant difference is not evidence of equivalence, so the caller
                passes the actual equivalence statistic (e.g. a TOST p and the percentile of the
                model within the animal distribution). Kept visually distinct from `sig_pairs`
                so the two claim types cannot be confused in a composite.
    """
    rng = np.random.default_rng(seed)
    nc_lo = nc_hi = None
    if noise_ceiling is not None:
        nc_lo, nc_hi = float(min(noise_ceiling)), float(max(noise_ceiling))
        ax.axhspan(nc_lo, nc_hi, color=COL_NC, alpha=0.55, zorder=0)
        ax.text(len(groups) - 0.45, 0.5 * (nc_lo + nc_hi), 'noise\nceiling',
                fontsize=fs - 1.5, color='0.5', va='center', ha='left')
    for i, (vals, col) in enumerate(zip(groups, colors)):
        v = np.asarray(vals, float); v = v[np.isfinite(v)]
        jx = rng.uniform(i - jitter, i + jitter, len(v))
        # Muted dots (small, very transparent, no edge): they show distribution shape but the
        # opaque mean±SD marker carries the primary visual weight (population comparison). Alpha is
        # low so dense groups (e.g. 325 inter-mouse pairs) don't bury the mean±SD marker on top.
        ax.scatter(jx, v, s=11, color=col, edgecolors='none', linewidths=0, alpha=0.3, zorder=4)
        ax.errorbar(i, v.mean(), yerr=v.std(), fmt='o', ms=5, color=col, lw=1.3, capsize=2.5,
                    capthick=1.0, markeredgecolor='white', markeredgewidth=0.5, zorder=5)
    if noise_ceiling is not None and nc_percent_group is not None:
        gi = labels.index(nc_percent_group) if isinstance(nc_percent_group, str) else int(nc_percent_group)
        cv = float(noise_ceiling[0])  # cross-validated bound = canonical % denominator
        gv = np.asarray(groups[gi], float); gv = gv[np.isfinite(gv)]
        ax.text(gi, nc_hi + 0.01, f'{gv.mean() / cv:.0%} NC', ha='center', va='bottom',
                fontsize=fs - 1.5, color=colors[gi])
    if sig_pairs:
        for x1, x2, y, text in sig_pairs:
            add_sig_bar(ax, x1, x2, y=y, text=text, fontsize=fs - 1.5)
    if equivalence is not None:
        ex1, ex2, ey, etext = equivalence
        ax.annotate('', xy=(ex2, ey), xytext=(ex1, ey),
                    arrowprops=dict(arrowstyle='-', lw=0.7, color='0.5'))
        ax.text(0.5 * (ex1 + ex2), ey + 0.008, etext, ha='center', va='bottom',
                fontsize=fs - 2.7, color='0.35', linespacing=1.05)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, fontsize=fs - 1)
    ax.set_ylabel(ylabel, fontsize=fs)
    _sparse_ticks(ax, x=False)  # y (RSA) sparse; x is categorical
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(axis='y', labelsize=fs - 1); sns.despine(ax=ax)


def plot_convergence_ax(ax, x, y, *, yerr=None, ref_value=None, ref_label='',
                        mark_x=None, mark_label='', color=COL_MODEL, log_x=True,
                        xlabel='', ylabel='', title='', fs=7):
    """
    Axes-level "metric vs sample size" curve with a horizontal reference line.

    Used for convergence / saturation diagnostics where a statistic is recomputed at increasing
    sample size and must approach a known target: the Poisson noise-matching sweep over repeat
    count (Figure 5 SI) and the neuron-subsampling curve. Kept here rather than inline so the
    two use one styling.

    ref_value : horizontal dashed reference (e.g. the uncorrected value the curve should approach),
                annotated with `ref_label` at the right edge.
    mark_x    : optional vertical marker (e.g. the sample size actually used), labelled `mark_label`.
    """
    x = np.asarray(x, float)
    ax.errorbar(x, np.asarray(y, float), yerr=yerr, fmt='-o', ms=3.4, lw=1.1,
                color=color, capsize=2.5, capthick=1.0, zorder=3)
    if ref_value is not None:
        ax.axhline(ref_value, color='k', lw=0.7, ls='--', zorder=1)
        if ref_label:
            ax.text(x.max(), ref_value, f'{ref_label} ', ha='right', va='bottom',
                    fontsize=fs - 2, color='0.3')
    if mark_x is not None:
        ax.axvline(mark_x, color='0.6', lw=0.6, ls=':', zorder=1)
        if mark_label:
            ax.text(mark_x, ax.get_ylim()[0], f' {mark_label}', ha='left', va='bottom',
                    fontsize=fs - 2.2, color='0.45')
    if log_x:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs - 1)
    sns.despine(ax=ax)


def plot_rsa_scatter_ax(ax, x, y_main, *, y_ctrl=None, label_main='trained twin',
                        label_ctrl='untrained', col_main=COL_MODEL, col_ctrl=COL_UNTRAIN,
                        xlabel='', ylabel='Model RSA', title='', annotate_rho=True,
                        legend=True, fs=7):
    """
    Axes-level RSA scatter + OLS regression: main series (scatter + solid line) and optional
    control series (lighter scatter + dashed line). Reports Spearman rho of the main series.
    Figure 5 panels D (vs session inter-mouse RSA) and E (vs unit count). Returns (rho, p).
    """
    from matplotlib.lines import Line2D
    x = np.asarray(x, float); ym = np.asarray(y_main, float)
    ok = np.isfinite(x) & np.isfinite(ym)
    if y_ctrl is not None:
        yc = np.asarray(y_ctrl, float); ok = ok & np.isfinite(yc)
    xlo, xhi = float(np.nanmin(x[ok])) * 0.92, float(np.nanmax(x[ok])) * 1.08
    xf = np.array([xlo, xhi])
    if y_ctrl is not None:
        ax.scatter(x[ok], yc[ok], s=10, color=col_ctrl, alpha=0.45, lw=0, zorder=2)
        sl, ic, *_ = linregress(x[ok], yc[ok]); ax.plot(xf, sl * xf + ic, color=col_ctrl,
                                                        lw=1.2, ls='--', alpha=0.75, zorder=1)
    ax.scatter(x[ok], ym[ok], s=18, color=col_main, alpha=0.85, edgecolors='white',
               linewidths=0.3, zorder=3)
    sl, ic, *_ = linregress(x[ok], ym[ok]); ax.plot(xf, sl * xf + ic, color=col_main,
                                                    lw=1.3, ls='-', alpha=0.85, zorder=2)
    rho, p = spearmanr(x[ok], ym[ok])
    if annotate_rho:
        ax.text(0.97, 0.05, f'{label_main}: rho={rho:+.2f}  {p_to_stars(p)}', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=fs - 1.5, color=col_main)
    if legend and y_ctrl is not None:
        ax.legend(handles=[Line2D([0], [0], color=col_main, lw=1.2, ls='-', label=label_main),
                           Line2D([0], [0], color=col_ctrl, lw=1.2, ls='--', label=label_ctrl)],
                  fontsize=fs - 2, frameon=False, loc='upper left')
    ax.set_xlim(xlo, xhi)
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_ylabel(ylabel, fontsize=fs)
    _sparse_ticks(ax)  # both axes continuous -> 3-4 ticks each
    if title:
        ax.set_title(title, fontsize=fs)
    ax.tick_params(labelsize=fs); sns.despine(ax=ax)
    return rho, p


# ═══════════════════════════════════════════════════════════════════════════
# Behavioral-modulation panels (Figure 3 main + SI) — axes-level
# ═══════════════════════════════════════════════════════════════════════════
SHAPE_COLORS = {'mono_inc': '#C44E52', 'mono_dec': '#4C72B0', 'U_min': '#55A868', 'invU_max': '#8172B3'}
_SHAPE_LBL = {'mono_inc': 'monotonic ↑', 'mono_dec': 'monotonic ↓',
              'U_min': 'U (center-min)', 'invU_max': 'inv-U (center-max)'}


def plot_tuning_shape_stack_ax(ax, frac, labels, *, cats=('mono_inc', 'mono_dec', 'U_min', 'invU_max'),
                               ylabel='Fraction of sig. neurons', legend=True, fs=7):
    """Stacked bar of per-variable tuning-shape composition. frac [n_var, 4] in `cats` order."""
    x = np.arange(frac.shape[0]); bottom = np.zeros(frac.shape[0])
    for j, cc in enumerate(cats):
        ax.bar(x, frac[:, j], bottom=bottom, color=SHAPE_COLORS[cc], label=_SHAPE_LBL[cc], width=0.8)
        bottom += frac[:, j]
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=fs - 1)
    ax.set_ylabel(ylabel, fontsize=fs); ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=fs - 1)
    if legend:
        ax.legend(fontsize=fs - 2, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.30))
    sns.despine(ax=ax)


def plot_mi_scatter_ax(ax, x, y, *, bw=None, nw=None, xlabel='', ylabel='', fs=7, ms=5, annotate=True,
                       regline=True, col='#444'):
    """Per-neuron signed-MI scatter (e.g. speed vs pupil), optional cell-type split + regression line.
    Legend (upper-left) and r-annotation (lower-right) are placed not to overlap. Returns (r, p)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if bw is not None and nw is not None:
        ax.scatter(x[bw], y[bw], s=ms, c=COL_EXC, alpha=0.75, lw=0, label=f'BW (n={int(bw.sum())})')
        ax.scatter(x[nw], y[nw], s=ms, c=COL_INH, alpha=0.75, lw=0, label=f'NW (n={int(nw.sum())})')
        ax.legend(fontsize=fs - 2.5, frameon=False, loc='upper left', handletextpad=0.2,
                  borderaxespad=0.15, labelspacing=0.25)
    else:
        ax.scatter(x[ok], y[ok], s=ms, c=col, alpha=0.7, lw=0)
    ax.axhline(0, color='#ccc', lw=0.5, zorder=0); ax.axvline(0, color='#ccc', lw=0.5, zorder=0)
    r, p = pearsonr(x[ok], y[ok])
    if regline:
        sl, ic = linregress(x[ok], y[ok])[:2]
        xf = np.array([np.nanmin(x[ok]), np.nanmax(x[ok])])
        ax.plot(xf, sl * xf + ic, color='k', lw=1.0, zorder=5)
    if annotate:
        ax.text(0.97, 0.04, f'r={r:+.2f} {p_to_stars(p)}', transform=ax.transAxes, ha='right',
                va='bottom', fontsize=fs - 1)
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_ylabel(ylabel, fontsize=fs)
    _sparse_ticks(ax); ax.tick_params(labelsize=fs - 1); sns.despine(ax=ax)
    return r, p
    return r, p


def plot_fraction_sig_ax(ax, frac_pos, frac_neg, labels, *, ylabel='Fraction significant', fs=7,
                         col_pos='#C44E52', col_neg='#4C72B0', legend=True, annotate=None):
    """
    Stacked +/- fraction-significant bars per variable.

    annotate : optional list of strings drawn just above each stacked bar (e.g. the total, which
               is the number this panel exists to report and is otherwise left to the reader).
    """
    x = np.arange(len(labels))
    ax.bar(x, frac_pos, color=col_pos, label='positive', width=0.8)
    ax.bar(x, frac_neg, bottom=frac_pos, color=col_neg, label='negative', width=0.8)
    if annotate is not None:
        for xi, fp, fn, t in zip(x, frac_pos, frac_neg, annotate):
            ax.text(xi, fp + fn, t, ha='center', va='bottom', fontsize=fs - 1)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=fs - 1)
    ax.set_ylabel(ylabel, fontsize=fs); ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=fs - 1)
    if legend:
        ax.legend(fontsize=fs - 2, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))
    sns.despine(ax=ax)


def plot_mi_violins_ax(ax, groups, labels, colors, *, group_bounds=None, annotate=None,
                       annotate_label=None, ylabel='signed MI', ref=0.0, ylim=None, fs=7):
    """
    Axes-level violins of a per-neuron quantity, one violin per behavioural variable.

    Used for the Figure-3 signed-MI panel and, with different inputs, for the even-energy SI panel.
    Consolidating all variables on ONE axis is the point: it is what makes the arousal-vs-posture
    gradient legible, which six separate histograms cannot show.

    groups       : list of 1-D arrays, one per variable (NaNs dropped)
    group_bounds : x positions at which to draw a light separator (e.g. between arousal/head/eye)
    annotate       : optional list of strings drawn in a row inside the top (e.g. '% positive')
    annotate_label : header naming what that row of numbers is — a bare row of percentages is
                     unreadable without it
    """
    x, ticks = 0.0, []
    for i, (v, c) in enumerate(zip(groups, colors)):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        pc = ax.violinplot(v, positions=[x], widths=0.8, showextrema=False)
        for body in pc['bodies']:
            body.set_facecolor(c); body.set_alpha(0.65); body.set_edgecolor('none')
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.vlines(x, q1, q3, color='black', lw=2.2, zorder=3)
        ax.plot(x, med, 'o', ms=3, color='white', mec='black', mew=0.8, zorder=4)
        if annotate is not None:
            # inside the axes, not above it — outside would collide with the panel title, and
            # dropped one line when a header names the row
            ax.annotate(annotate[i], (x, ax.get_ylim()[1] if ylim is None else ylim[1]),
                        ha='center', va='top', textcoords='offset points',
                        xytext=(0, -(fs + 3) if annotate_label else 0))
        ticks.append(x)
        x += 1.0 + (0.4 if group_bounds and i + 1 in group_bounds else 0.0)
    if group_bounds:
        for b in group_bounds:
            if b < len(ticks):
                ax.axvline(0.5 * (ticks[b - 1] + ticks[b]), color='0.85', lw=0.8)
    ax.axhline(ref, color='#888888', lw=0.7, ls='--')
    ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=30, ha='right')
    ax.set_ylabel(ylabel, fontsize=fs)
    if ylim:
        ax.set_ylim(*ylim)
    if annotate_label:
        ax.text(0.5, 1.0, annotate_label, transform=ax.transAxes, ha='center', va='top',
                color='0.45', fontsize=fs)
    sns.despine(ax=ax)
    return ticks


def plot_gain_vs_tuning_ax(ax, mean_abs, mean_signed, labels, colors, *, offsets=None,
                           xerr=None, yerr=None, lim=None, ticks=None,
                           diag_label=None, zero_label=None,
                           xlabel='mean |MI|', ylabel='mean signed MI', fs=7):
    """
    Axes-level gain-vs-tuning summary: mean |MI| (how strongly tuned) against mean signed MI (how
    consistent the direction is), one point per behavioural variable.

    The dotted identity marks "every neuron modulated in the same direction": variables on it are
    pure GAIN, variables falling to the zero line at comparable |MI| are TUNED with mixed direction.
    offsets    : optional {label: (dx, dy, ha)} to separate crowded annotations.
    lim/ticks  : applied to BOTH axes, so the two scales are directly comparable.
    diag_label : rides the identity line, rotated to match it on screen (all points lie below the
                 line by construction, |mean signed| <= mean |MI|, so that wedge is always free).
    zero_label : sits on the zero line at the left edge.
    """
    for i, lab in enumerate(labels):
        if xerr is not None or yerr is not None:
            ax.errorbar(mean_abs[i], mean_signed[i],
                        xerr=None if xerr is None else xerr[i],
                        yerr=None if yerr is None else yerr[i],
                        fmt='none', ecolor=colors[i], elinewidth=0.9, capsize=1.8, zorder=2)
        ax.scatter(mean_abs[i], mean_signed[i], s=30, color=colors[i],
                   edgecolors='white', linewidths=0.5, zorder=3)
        dx, dy, ha = (offsets or {}).get(lab, (4, 2, 'left'))
        ax.annotate(lab, (mean_abs[i], mean_signed[i]), ha=ha, color=colors[i],
                    textcoords='offset points', xytext=(dx, dy))
    ax.axhline(0, color='#888888', lw=0.7, ls='--')
    xm = max(ax.get_xlim()[1], float(np.max(mean_abs)) * 1.05)
    ax.plot([0, xm], [0, xm], color='0.85', lw=0.7, ls=':', zorder=1)
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_ylabel(ylabel, fontsize=fs)
    if lim is not None:
        ax.set_xlim(*lim); ax.set_ylim(*lim)
    if ticks is not None:
        ax.set_xticks(ticks); ax.set_yticks(ticks)
    if diag_label:
        # rotate to the identity line's on-screen angle, which is only 45 deg if the box is square
        (px0, py0), (px1, py1) = ax.transData.transform([(0, 0), (xm, xm)])
        x0, x1 = ax.get_xlim()
        xa = x0 + 0.58 * (x1 - x0)   # clear of the zero-line label at the left edge
        ax.annotate(diag_label, (xa, xa), color='0.45', ha='center', va='bottom',
                    rotation=np.degrees(np.arctan2(py1 - py0, px1 - px0)),
                    rotation_mode='anchor', fontsize=fs)
    if zero_label:
        # above the zero line at the right edge, mirroring the identity label at the left
        ax.text(0.98, 0.0, zero_label, transform=ax.get_yaxis_transform(), color='0.45',
                ha='right', va='bottom', fontsize=fs)
    sns.despine(ax=ax)


def plot_mi_corr_matrix_ax(ax, C, labels, *, fs=7, cmap='RdBu_r', annotate=True):
    """N x N MI correlation heatmap with annotations. Returns the image handle."""
    n = len(labels); im = ax.imshow(C, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=fs - 1); ax.set_yticklabels(labels, fontsize=fs - 1)
    if annotate:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{C[i, j]:.2f}', ha='center', va='center', fontsize=fs - 2,
                        color='k' if abs(C[i, j]) < 0.6 else 'w')
    return im


def plot_celltype_mi_hist_ax(ax, mi, bw, nw, *, xlabel='signed MI', title='', fs=7, bins=24):
    """Overlaid BW(blue)/NW(red) MI histograms + medians + MWU p. Returns (mbw, mnw, p)."""
    a = mi[bw]; b = mi[nw]; a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    lo, hi = np.nanpercentile(mi[np.isfinite(mi)], [2, 98]); edges = np.linspace(lo, hi, bins)
    ax.hist(a, bins=edges, density=True, color=COL_EXC, alpha=0.55, label='BW')
    ax.hist(b, bins=edges, density=True, color=COL_INH, alpha=0.55, label='NW')
    mbw, mnw = np.median(a), np.median(b)
    ax.axvline(mbw, color=COL_EXC, lw=1.4); ax.axvline(mnw, color=COL_INH, lw=1.4); ax.axvline(0, color='#bbb', lw=0.6)
    try:
        p = mannwhitneyu(a, b, alternative='two-sided')[1]
    except Exception:
        p = np.nan
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_title(f'{title} {p_to_stars(p)}', fontsize=fs - 1)
    ax.tick_params(labelsize=fs - 1); _sparse_ticks(ax, y=False); sns.despine(ax=ax)
    return mbw, mnw, p


def plot_signed_unsigned_ax(ax, mean_signed, mean_abs, labels, *, fs=7):
    """Per-variable mean signed MI vs mean |MI| scatter (sign-consistency)."""
    ax.scatter(mean_abs, mean_signed, s=36, c='#444', zorder=3)
    for i, l in enumerate(labels):
        ax.annotate(l, (mean_abs[i], mean_signed[i]), fontsize=fs - 2, xytext=(3, 2), textcoords='offset points')
    lim = float(np.max(mean_abs)) * 1.15
    ax.plot([0, lim], [0, lim], '--', color='#aaa', lw=0.8); ax.plot([0, lim], [0, -lim], '--', color='#ddd', lw=0.8)
    ax.axhline(0, color='#bbb', lw=0.6); ax.set_xlim(0, lim)
    ax.set_xlabel('mean |MI|', fontsize=fs); ax.set_ylabel('mean signed MI', fontsize=fs)
    _sparse_ticks(ax); ax.tick_params(labelsize=fs - 1); sns.despine(ax=ax)


def plot_sf_tuning_break_ax(ax, sf_cpd, ys, labels, colors, *, zero_x=0.0045,
                            ticks=(0.01, 0.02, 0.04, 0.08, 0.16), xlim=(0.0038, 0.30),
                            xlabel='Spatial frequency [cpd]', ylabel='FR [Hz]',
                            ms=2.5, lw=1.0, legend=True, fs=7):
    """
    Axes-level: SF tuning curves on a log axis with SF = 0 (full-field flicker) drawn on a broken
    axis to the left, in the style of Niell & Stryker 2008 Fig. 2E.

    Parameters
    ----------
    ax      : matplotlib Axes
    sf_cpd  : 1-D SF values in cycles/degree; a 0 entry is drawn at `zero_x` behind a // break
    ys      : list of 1-D responses (same length as sf_cpd)
    labels, colors : per-curve legend labels / colours
    zero_x  : x position (cpd, log axis) standing in for SF = 0
    ticks   : SF tick positions (labelled without the leading zero), plus '0' at zero_x.
              The default stops at .16 because the highest SF tested is 32 cycles/image =
              0.267 cpd; a .32 tick would sit beyond the data. Fitted-preference axes, where
              the DoG fit bound really is 0.32 cpd, pass that tick explicitly.
    """
    sf = np.asarray(sf_cpd, float); z = sf == 0
    for y, lab, col in zip(ys, labels, colors):
        y = np.asarray(y, float)
        ax.plot(sf[~z], y[~z], '-o', color=col, ms=ms, lw=lw, label=lab)
        if z.any():
            i0 = np.where(z)[0][0]; i1 = np.where(~z)[0][np.argmin(sf[~z])]
            ax.plot([zero_x, sf[i1]], [y[i0], y[i1]], ':', color=col, lw=0.8 * lw)
            ax.plot(zero_x, y[i0], 'o', color=col, ms=ms)
    ax.set_xscale('log'); ax.minorticks_off()
    ax.set_xticks([zero_x, *ticks])
    ax.set_xticklabels(['0'] + [f'{t:g}'.lstrip('0') for t in ticks], fontsize=fs)
    ax.set_xlim(*xlim); ax.set_ylim(bottom=0)
    ax.text(np.sqrt(zero_x * ticks[0]), 0, '//', transform=ax.get_xaxis_transform(),
            ha='center', va='center', fontsize=fs, clip_on=False, zorder=5)
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_ylabel(ylabel, fontsize=fs)
    if legend:
        ax.legend(frameon=False, fontsize=fs, loc='upper left')


def plot_crf_fit_ax(ax, contrasts, ys, fits, labels, colors, *, log_x=True, n_fit=200,
                    ticks_log=(1, 3, 10, 30, 100), xlabel='Contrast [%]', ylabel='FR [Hz]',
                    ms=2.5, lw=1.1, legend=True, fs=7):
    """
    Axes-level: contrast responses as open markers with their hyperbolic-ratio fit as a solid line,
    R(c) = R_base + R_max c^n / (c50^n + c^n) (Albrecht & Hamilton 1982; Atallah et al. 2012).
    Legend shows the fitted exponent.

    Parameters
    ----------
    contrasts : 1-D contrasts in [0, 1] (plotted as %); 0 is omitted on a log axis
    ys        : list of 1-D responses, same units as the fit parameters
    fits      : list of dicts with keys r_max, c50, n, r_base (same units as ys)
    log_x     : log contrast axis (default) or linear
    """
    c = np.asarray(contrasts, float)
    for y, f, lab, col in zip(ys, fits, labels, colors):
        y = np.asarray(y, float); m = c > 0 if log_x else np.ones(c.size, bool)
        ax.plot(c[m] * 100, y[m], 'o', color=col, ms=ms, mfc='white', mew=0.8)
        cc = (np.logspace(np.log10(c[c > 0].min()), np.log10(c.max()), n_fit) if log_x
              else np.linspace(0, c.max(), n_fit))
        yf = f['r_base'] + f['r_max'] * cc ** f['n'] / (f['c50'] ** f['n'] + cc ** f['n'])
        ax.plot(cc * 100, yf, '-', color=col, lw=lw, label=f"{lab}  n = {f['n']:.1f}")
    if log_x:
        ax.set_xscale('log'); ax.minorticks_off()
        ax.set_xticks(list(ticks_log)); ax.set_xticklabels([f'{t:g}' for t in ticks_log], fontsize=fs)
    else:
        ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel, fontsize=fs); ax.set_ylabel(ylabel, fontsize=fs)
    if legend:
        ax.legend(frameon=False, fontsize=fs, loc='upper left')


def plot_mirrored_hist_ax(ax, values_top, values_bottom, bins,
                          label_top='BW', label_bottom='NW',
                          color_top=COL_EXC, color_bottom=COL_INH, *,
                          pct=True, n_top=None, n_bottom=None,
                          lp_top=None, lp_bottom=None, lp_label='L.P.',
                          edgecolor='k', edge_lw=0.4, alpha=0.75, median_line=True,
                          central='median', stat_test='mwu',
                          yticks=None, xticks=None, log_x=False, ylim=None, median_frac=1.0,
                          xlabel='', ylabel=None, label_loc='right', show_labels=True, fs=7):
    """
    Axes-level mirrored histogram of two unpaired populations, Figure 2 style (2026-09-14): upper
    population up, lower population down; bars with a thin edge; one median line per population drawn
    only within its own half; population labels in the corners given by `label_loc` ('right'/'left').
    Distinct from `plot_mirrored_hist` (kept unchanged for existing figures).

    Parameters
    ----------
    bins            : bin edges
    pct             : bars as % of each population (n_top / n_bottom override the denominators, e.g.
                      to include low-pass cells shown in a separate L.P. bar)
    lp_top/lp_bottom: optional counts for a categorical low-pass bar right of the data, after a // break
    yticks          : magnitudes for the y ticks, mirrored (e.g. (0, 20) -> -20, 0, 20)
    ylim            : symmetric y limit (magnitude); pass the same value to every panel for a shared scale
    median_frac     : median lines run from 0 to this fraction of the y limit (keeps them clear of labels)
    xticks          : x tick positions (data range); the L.P. tick is appended automatically
    Returns the two-sided Mann-Whitney U p-value.
    """
    vt = np.asarray(values_top, float);    vt = vt[np.isfinite(vt)]
    vb = np.asarray(values_bottom, float); vb = vb[np.isfinite(vb)]
    edges = np.asarray(bins, float)
    ht, _ = np.histogram(vt, bins=edges); hb, _ = np.histogram(vb, bins=edges)
    dt = n_top if n_top is not None else len(vt) + (lp_top or 0)
    db = n_bottom if n_bottom is not None else len(vb) + (lp_bottom or 0)
    st = 100.0 / max(dt, 1) if pct else 1.0; sb = 100.0 / max(db, 1) if pct else 1.0
    ht = ht * st; hb = hb * sb
    if log_x:
        ctr = np.sqrt(edges[:-1] * edges[1:])
        left = edges[:-1]; w = np.diff(edges)
        bar_kw = dict(width=w, align='edge')
        xs = left
    else:
        xs = 0.5 * (edges[:-1] + edges[1:]); w = np.diff(edges); bar_kw = dict(width=w)
    ekw = dict(edgecolor=edgecolor, linewidth=edge_lw) if edgecolor is not None else dict(linewidth=0)
    ax.bar(xs,  ht, color=color_top,    alpha=alpha, **bar_kw, **ekw)
    ax.bar(xs, -hb, color=color_bottom, alpha=alpha, **bar_kw, **ekw)
    hmax = max(ht.max() if ht.size else 0, hb.max() if hb.size else 0)
    lp_ht = lp_hb = 0.0
    _lpx = None
    if lp_top is not None and lp_bottom is not None and not log_x:
        _bw = float(np.median(w)); _gap = 0.6 * _bw
        _lpx = float(edges[-1]) + _gap + _bw / 2.0
        lp_ht = 100.0 * lp_top / max(dt, 1) if pct else float(lp_top)
        lp_hb = 100.0 * lp_bottom / max(db, 1) if pct else float(lp_bottom)
        ax.bar([_lpx], [lp_ht], width=_bw, color=color_top, alpha=alpha, **ekw)
        ax.bar([_lpx], [-lp_hb], width=_bw, color=color_bottom, alpha=alpha, **ekw)
        hmax = max(hmax, lp_ht, lp_hb)
    ym = 1.12 * hmax
    if yticks is not None:
        ym = max(ym, 1.05 * max(yticks))
    if ylim is not None:
        ym = float(ylim)
    ax.axhline(0, color='k', lw=0.5)
    if median_line:
        # `central` picks the summary line: 'median', 'mean', or 'geomean' (the geometric mean,
        # i.e. the mean taken in log space). Use 'geomean' for log-distributed quantities plotted
        # on a log axis — the arithmetic mean of such a quantity is not the centre of the drawn
        # distribution, and a line at it lands visibly off the mode.
        def _ctr(v):
            if central == 'median':
                return float(np.median(v))
            if central == 'mean':
                return float(np.mean(v))
            if central == 'geomean':
                vp = v[v > 0]
                return float(np.exp(np.mean(np.log(vp)))) if vp.size else np.nan
            raise ValueError(f"central must be 'median', 'mean' or 'geomean', got {central!r}")
        if len(vt): ax.plot([_ctr(vt)] * 2, [0, median_frac * ym], color=color_top, lw=1.0)
        if len(vb): ax.plot([_ctr(vb)] * 2, [0, -median_frac * ym], color=color_bottom, lw=1.0)
    ax.set_ylim(-ym, ym)
    if yticks is not None:
        mags = sorted(set(abs(float(t)) for t in yticks))
        ax.set_yticks(sorted(set([-m for m in mags] + mags)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f'{abs(v):g}'))
    if log_x:
        ax.set_xscale('log')
    if _lpx is not None:
        _xm = float(edges[-1]) + _gap * 0.5; _s = _gap * 0.25; _yb = 0.5 * ym
        ax.plot([_xm - _s, _xm], [-_yb, _yb], color='k', lw=0.5, clip_on=False)
        ax.plot([_xm, _xm + _s], [-_yb, _yb], color='k', lw=0.5, clip_on=False)
        ax.set_xlim(edges[0], _lpx + _bw)
        _xt = list(xticks) if xticks is not None else [t for t in ax.get_xticks() if edges[0] <= t <= edges[-1]]
        ax.set_xticks(_xt + [_lpx])
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _p: (lp_label if abs(v - _lpx) < 0.4 * _bw else f'{v:g}')))
    else:
        ax.set_xlim(edges[0], edges[-1])
        if xticks is not None:
            ax.set_xticks(list(xticks))
    # The summary LINE and the TEST must describe the same quantity: a rank test beside a mean
    # line is internally inconsistent. stat_test='perm' pairs with central='mean'/'geomean'.
    p = np.nan
    if len(vt) > 2 and len(vb) > 2:
        if stat_test == 'perm':
            _a, _b = (np.log(vt[vt > 0]), np.log(vb[vb > 0])) if central == 'geomean' else (vt, vb)
            _, p = perm_test_mean_diff(_a, _b, n_perm=20000, seed=0)
        else:
            p = mannwhitneyu(vt, vb, alternative='two-sided').pvalue
    xr, ha = (0.98, 'right') if label_loc == 'right' else (0.02, 'left')
    # n = the denominator of the bars: with an L.P. bar (or explicit n_top/n_bottom) that is the whole population
    nt = int(dt) if (n_top is not None or lp_top is not None) else len(vt)
    nbm = int(db) if (n_bottom is not None or lp_bottom is not None) else len(vb)
    if show_labels:
        ax.text(xr, 0.97, f'{label_top}  n={nt}', transform=ax.transAxes, ha=ha, va='top', color=color_top, fontsize=fs - 1)
        ax.text(xr, 0.03, f'{label_bottom}  n={nbm}', transform=ax.transAxes, ha=ha, va='bottom', color=color_bottom, fontsize=fs - 1)
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel if ylabel is not None else ('% of cells' if pct else 'Cells'), fontsize=fs)
    ax.tick_params(labelsize=fs)
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    return p
