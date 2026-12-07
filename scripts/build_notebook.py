"""Generate notebooks/01_walkthrough.ipynb (executed with: jupyter nbconvert --execute --inplace)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Tennessee Eastman Process walkthrough\n\n"
       "Exploration of the extended TEP dataset (Rieth et al., 2017) and a tour of the results produced by "
       "`scripts/run_all.sh`. Requires `data/processed/` (run `scripts/download_data.py` and "
       "`scripts/prepare_data.py` first)."),
    code("import sys, json\nsys.path.insert(0, '../src')\nimport numpy as np, matplotlib.pyplot as plt\n"
         "from tep import config as C\nfrom tep.data import load\n"
         "plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110})"),
    md("## 1. The data\n\n"
       "* 52 variables sampled every 3 min: 22 continuous measurements (flows, T, P, levels), 19 analyzer "
       "compositions (sampled every 6 or 15 min, with dead time) and 11 valve positions.\n"
       "* Fault-free training: 500 runs x 25 h. Faulty training: 20 faults x 500 runs x 25 h, fault at 1 h.\n"
       "* Testing: 500 runs x 48 h per scenario, fault at 8 h. Every run uses a different random seed, which is "
       "what makes this extended set far more reliable than the original 22-run Braatz files."),
    code("ff = load('ff_train'); ft = load('faulty_test')\nprint('fault-free train', ff.shape, '| faulty test', ft.shape)"),
    code("idx = [C.VARIABLES.index(v) for v in ('xmeas_7', 'xmeas_9', 'xmeas_38', 'xmv_10')]\n"
         "th = np.arange(960) * 3 / 60\nfig, axes = plt.subplots(len(idx), 1, figsize=(10, 7), sharex=True)\n"
         "for ax, i in zip(axes, idx):\n"
         "    ax.plot(th, ft[0, 0, :, i], color='#8a8a8a', lw=1, label='IDV(1)')\n"
         "    ax.plot(th, ft[3, 0, :, i], color='#257de0', lw=1, label='IDV(4)')\n"
         "    ax.axvline(8, ls=':', color='k'); ax.set_ylabel(C.VARIABLES[i])\n"
         "    ax.set_title(C.VARIABLE_DESCRIPTIONS[C.VARIABLES[i]], fontsize=9, loc='left')\n"
         "axes[0].legend(); axes[-1].set_xlabel('time (h)'); plt.tight_layout()"),
    md("IDV(4) (reactor cooling-water step) is almost invisible in reactor temperature because the control loop "
       "compensates, and the fault shows up in the **cooling-water valve** (xmv_10). This is why multivariate monitoring "
       "beats univariate limits: the controller hides faults from the controlled variables."),
    md("## 2. PCA baseline"),
    code("pca = json.load(open('../results/metrics/pca.json'))\nev = np.array(pca['eigval'])\n"
         "plt.figure(figsize=(7, 3)); plt.plot(np.cumsum(ev) / ev.sum() * 100, marker='o', ms=3, color='#257de0')\n"
         "plt.axhline(90, ls='--', color='#dc3c3d'); plt.axvline(pca['n_components'] - 1, ls=':', color='k')\n"
         "plt.xlabel('number of components'); plt.ylabel('cumulative variance (%)')\n"
         "print('components kept:', pca['n_components'])"),
    code("for r in pca['results']:\n"
         "    print(f\"{r['method']:30s} FAR {r['far']*100:4.1f} %   mean FDR {np.mean(list(r['fdr'].values()))*100:4.1f} %\")"),
    md("Theoretical limits assume independent Gaussian samples. TEP data are autocorrelated, so the SPE "
       "theoretical limit gives a higher false alarm rate than the nominal 1 %. All methods therefore use the "
       "99th percentile of held-out normal runs as the limit, which puts every method at the same ~1 % FAR."),
    md("## 3. Results summary"),
    code("from IPython.display import Markdown, Image, display\n"
         "display(Markdown(open('../results/results_tables.md').read()))"),
    code("display(Image('../results/figures/detection_rate_heatmap.png'))"),
    code("display(Image('../results/figures/monitoring_charts.png'))"),
    code("display(Image('../results/figures/confusion_clf_cnn.png'))"),
    code("display(Image('../results/figures/soft_sensor.png'))"),
]
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "01_walkthrough.ipynb"
nbf.write(nb, out)
print(out)
