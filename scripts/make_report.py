"""Build result figures (results/figures/*.png) and markdown tables (results/results_tables.md)
from the metrics/scores written by the training scripts."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep import config as C  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
CRITICAL, MUTED, INK, INK2, GRID = "#dc3c3d", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight", "lines.linewidth": 1.6,
})
M = C.RESULTS_DIR / "metrics"
S = C.RESULTS_DIR / "scores"
C.FIG_DIR.mkdir(parents=True, exist_ok=True)


def j(name):
    p = M / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ collect detection results
methods = []
pca = j("pca")
methods += [r for r in pca["results"] if "theoretical" not in r["method"]]
for tag in ("ae", "ae_w10"):
    if (r := j(tag)):
        methods += r["results"]
for tag in ("clf_cnn", "clf_lstm"):
    if (r := j(tag)):
        methods += r["results"]

faults = list(range(1, 21))
det = [f for f in faults if f not in C.UNDETECTABLE_FAULTS]
# Delay is only meaningful where a method reliably detects the fault: average it over the
# faults that *every* method in the table detects with FDR >= 75 %.
common = [f for f in faults if all(r["fdr"][str(f)] >= 0.75 for r in methods)]
lines = ["## Fault detection (test set: 500 fault-free runs, 50 runs x 20 faults, 99 % limits)\n",
         "| Method | Needs fault labels? | FAR (%) | Mean FDR, all 20 faults (%) | Mean FDR, 17 detectable (%) "
         "| Mean detection delay* (min) |",
         "|---|---|---|---|---|---|"]
for r in methods:
    sup = "yes" if "classifier" in r["method"] else "no"
    fdr_all = np.mean([r["fdr"][str(f)] for f in faults]) * 100
    fdr_det = np.mean([r["fdr"][str(f)] for f in det]) * 100
    delays = [r["delay_min"][str(f)] for f in common]
    lines.append(f"| {r['method']} | {sup} | {r['far'] * 100:.2f} | {fdr_all:.1f} | {fdr_det:.1f} | "
                 f"{np.mean(delays):.0f} |")

lines.append(f"\n*FAR = false alarm rate on fault-free test runs; FDR = fraction of post-onset samples flagged. "
             f"Delay = median over runs of the time to the first alarm confirmed by 3 consecutive samples, "
             f"averaged over the faults every method detects (FDR >= 75 %): IDV{common}.")
lines += ["\n### Detection rate per fault (%)\n",
          "| Fault | Description | " + " | ".join(r["method"] for r in methods) + " |",
          "|---|---|" + "---|" * len(methods)]
for f in faults:
    vals = [r["fdr"][str(f)] * 100 for r in methods]
    best = max(vals)
    cells = [f"**{v:.0f}**" if v == best else f"{v:.0f}" for v in vals]
    lines.append(f"| IDV({f}) | {C.FAULT_DESCRIPTIONS[f]} | " + " | ".join(cells) + " |")

# heatmap figure
mat = np.array([[r["fdr"][str(f)] for f in faults] for r in methods])
fig, ax = plt.subplots(figsize=(11, 0.55 * len(methods) + 1.4))
im = ax.imshow(mat * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(20), [str(f) for f in faults])
ax.set_yticks(range(len(methods)), [r["method"] for r in methods])
ax.set_xlabel("Fault IDV(k)")
ax.grid(False)
for i in range(mat.shape[0]):
    for k in range(mat.shape[1]):
        ax.text(k, i, f"{mat[i, k] * 100:.0f}", ha="center", va="center", fontsize=8,
                color="white" if mat[i, k] > 0.6 else INK)
for k, f in enumerate(faults):
    if f in C.UNDETECTABLE_FAULTS:
        ax.get_xticklabels()[k].set_color(MUTED)
ax.set_title("Fault detection rate (%) on unseen test runs (grey faults: no observable signature)")
cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
cb.outline.set_visible(False)
cb.set_label("detection rate (%)")
fig.savefig(C.FIG_DIR / "detection_rate_heatmap.png")
plt.close(fig)

# ------------------------------------------------------------------ monitoring chart example
sc = np.load(S / "pca.npz")
ae_tag = "ae_w10" if (S / "ae_w10.npz").exists() else "ae"
ae = np.load(S / f"{ae_tag}.npz")
fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True)
th = np.arange(960) * C.SAMPLE_MIN / 60
w_ae = 10 if ae_tag == "ae_w10" else 1
onset_h = C.ONSET_TEST * C.SAMPLE_MIN / 60
box = dict(facecolor="white", edgecolor="none", pad=1.5)
for col, f in enumerate((1, 11)):
    for row, (y, lim, name, c) in enumerate([
        (sc["t2_f"][f - 1, 0], float(sc["t2_lim"]), "PCA T²", BLUE),
        (sc["spe_f"][f - 1, 0], float(sc["spe_lim"]), "PCA SPE", BLUE),
        (ae["s_f"][f - 1, 0], float(ae["lim"]), "Autoencoder error", ORANGE),
    ]):
        ax = axes[row, col]
        y = np.array(y, float)
        y[: max(w_ae - 1, 0) if row == 2 else 0] = np.nan  # window warm-up: no score yet
        ax.semilogy(th, y, color=c, lw=1.2)
        ax.axhline(lim, color=CRITICAL, ls="--", lw=1.2)
        ax.axvline(onset_h, color=MUTED, ls=":", lw=1.2)
        ax.set_ylabel(name)
        ax.text(0.01, 0.97, "99 % limit (dashed)" if row == 0 else "", transform=ax.transAxes, va="top",
                fontsize=8, color=CRITICAL, bbox=box)
        if row == 0:
            ax.set_title(f"IDV({f}): {C.FAULT_DESCRIPTIONS[f]}", fontsize=10)
        if row == 2:
            ax.set_xlabel("time (h), fault introduced at 8 h (dotted line)")
fig.tight_layout()
fig.savefig(C.FIG_DIR / "monitoring_charts.png")
plt.close(fig)

# ------------------------------------------------------------------ classifier
for tag, label in (("clf_cnn", "1D-CNN"), ("clf_lstm", "LSTM")):
    r = j(tag)
    if not r:
        continue
    cls = r["classification"]
    cm = np.array(cls["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    names = ["N" if c == 0 else str(c) for c in cls["classes"]]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for k in range(len(names)):
            if cmn[i, k] >= 0.01:
                ax.text(k, i, f"{cmn[i, k] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, k] > 0.6 else INK)
    ax.set_xlabel("predicted class (N = normal)")
    ax.set_ylabel("true class")
    ax.set_title(f"{label} classifier: row-normalised confusion (%), accuracy {cls['accuracy'] * 100:.1f} %")
    fig.savefig(C.FIG_DIR / f"confusion_{tag}.png")
    plt.close(fig)

lines += ["\n## Fault classification (windows fully after onset + all fault-free test windows)\n",
          "| Model | Accuracy (%) | Macro-F1 (%) | Normal-class recall (%) | "
          "Faults 3/9/15 classified as normal (%) |", "|---|---|---|---|---|"]
for tag, label in (("clf_cnn", "1D-CNN"), ("clf_lstm", "LSTM")):
    if (r := j(tag)):
        c = r["classification"]
        ex = np.mean(list(c["excluded_faults_predicted_normal"].values())) * 100
        lines.append(f"| {label} (1-h window) | {c['accuracy'] * 100:.1f} | {c['macro_f1'] * 100:.1f} | "
                     f"{c['recall']['0'] * 100:.1f} | {ex:.0f} |")
    else:
        continue
for tag, label in (("clf_cnn", "1D-CNN"), ("clf_lstm", "LSTM")):
    if (r := j(tag)):
        rec = r["classification"]["recall"]
        lines.append(f"\n{label} per-class recall (%): " + ", ".join(
            f"{'N' if k == '0' else 'IDV(' + k + ')'} {v * 100:.0f}" for k, v in rec.items()))

# ------------------------------------------------------------------ soft sensor
ss = j("soft_sensor")
if ss:
    lines += [f"\n## Soft sensor: {ss['target']} from 33 cheap measurements (no analyzers)\n",
              "| Model | RMSE normal (mol %) | R² normal | RMSE during faults (mol %) | R² during faults |",
              "|---|---|---|---|---|"]
    for name, r in ss["results"].items():
        lines.append(f"| {name} | {r['normal']['rmse']:.4f} | {r['normal']['r2']:.3f} | "
                     f"{r['faulty']['rmse']:.4f} | {r['faulty']['r2']:.3f} |")
    lines.append(f"\nStd. dev. of the analyzer signal in normal test runs: {ss['target_std_normal_test']:.4f} mol %.")
    sp = np.load(S / "soft_sensor.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for ax, (split, run, title) in zip(axes, [("normal", 0, "Normal operation (test run)"),
                                             ("faulty", 7 * 50 + 0, "IDV(8) random feed-composition upset (test run)")]):
        y = sp[f"y_{split}"][run]
        ax.step(th, y, where="post", color=MUTED, lw=1.6, label="analyzer (15-min GC)")
        ax.plot(th, sp[f"Dynamic PLS_{split}"][run], color=BLUE, lw=1.4, label="dynamic PLS")
        ax.plot(th, sp[f"1D-CNN_{split}"][run], color=AQUA, lw=1.4, label="1D-CNN")
        if split == "faulty":
            ax.axvline(C.ONSET_TEST * C.SAMPLE_MIN / 60, color=MUTED, ls=":", lw=1.2)
        ax.set_title(title)
        ax.set_xlabel("time (h)")
        ax.set_xlim(4, 28)
    axes[0].set_ylabel("E in product (mol %)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "soft_sensor.png")
    plt.close(fig)

out = C.RESULTS_DIR / "results_tables.md"
out.write_text("\n".join(lines) + "\n")
print(out.read_text())
