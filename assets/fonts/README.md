# Bundled fonts

`SourceSans3-*.ttf` — Adobe Source Sans 3, release 3.052R, from
<https://github.com/adobe-fonts/source-sans/releases/tag/3.052R>.

Licensed under the SIL Open Font License 1.1 (`LICENSE-SourceSans3.txt`), which permits
redistribution. Four faces are bundled (Regular, Italic, Semibold, Bold) rather than the full
14-weight family, to keep the repository small.

**Why bundle rather than rely on a system install.** `src/plot_utils.figure_style()` asks for
Source Sans 3 and silently falls back to Arial when it is absent. That fallback was active on the
authoring machine, so every figure was being set in Arial while the code claimed otherwise.
Registering these files with matplotlib's `font_manager` at import time makes the typography
reproducible for anyone who clones the repository, with no system font installation.
