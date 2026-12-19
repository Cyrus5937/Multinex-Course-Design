from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

root = Path("results/course_metrics")
out = Path("results/course_figures")
out.mkdir(parents=True, exist_ok=True)

with open(root / "summary_metrics.csv") as f:
    summary = list(csv.DictReader(f))

with open(root / "per_image_metrics.csv") as f:
    details = list(csv.DictReader(f))

datasets = ["LOL-v1", "LOL-v2-real", "LOL-v2-synthetic"]
labels = ["LOL-v1", "LOL-v2-real", "LOL-v2-synthetic"]
methods = ["Gamma", "CLAHE", "Multinex", "Multinex-Nano"]
short_names = ["Gamma", "CLAHE", "Multinex", "Nano"]
metrics = ["PSNR", "SSIM", "LPIPS"]
titles = ["PSNR (dB)", "SSIM", "LPIPS"]
colors = ["#94A3B8", "#E6A157", "#3677B5", "#42A58D"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

def save_figure(fig, name):
    fig.savefig(out / f"{name}.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf",
                bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}")

# Figure 1: Quantitative comparison
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
x = np.arange(len(datasets))
width = 0.19

for ax, metric, title in zip(axes, metrics, titles):
    for i, method in enumerate(methods):
        values = [
            float(next(r[metric] for r in summary
                       if r["Dataset"] == d
                       and r["Method"] == method))
            for d in datasets
        ]
        bars = ax.bar(
            x + (i - 1.5) * width, values,
            width, label=method, color=colors[i]
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=7,
                     padding=2, rotation=90)

    ax.set_xticks(x, labels, rotation=12)
    ax.set_ylabel(title)
    ax.set_title(title + (" (lower is better)"
                 if metric == "LPIPS"
                 else " (higher is better)"))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

handles, legend = axes[0].get_legend_handles_labels()
fig.legend(handles, legend, loc="upper center",
           ncol=4, frameon=False)
fig.tight_layout(rect=[0, 0, 1, 0.88])
save_figure(fig, "01_quantitative_comparison")

# Figure 2: Per-image metric distributions
fig, axes = plt.subplots(3, 3, figsize=(15, 11),
                         sharey="row")

for i, metric in enumerate(metrics):
    for j, dataset in enumerate(datasets):
        ax = axes[i, j]

        values = [
            [float(r[metric]) for r in details
             if r["Dataset"] == dataset
             and r["Method"] == method]
            for method in methods
        ]

        bp = ax.boxplot(
            values, tick_labels=short_names,
            patch_artist=True, showfliers=True,
            medianprops={"color": "black"}
        )

        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        ax.set_title(dataset)
        ax.set_ylabel(titles[i])
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
save_figure(fig, "02_metric_boxplots")

# Figure 3: Qualitative comparison
paths = {
    "LOL-v1": (
        "data/LOLv1/Test/input",
        "data/LOLv1/Test/target"
    ),
    "LOL-v2-real": (
        "data/LOLv2/Real_captured/Test/Low",
        "data/LOLv2/Real_captured/Test/Normal"
    ),
    "LOL-v2-synthetic": (
        "data/LOLv2/Synthetic/Test/Low",
        "data/LOLv2/Synthetic/Test/Normal"
    )
}

def read_rgb(path):
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(3, 6, figsize=(19, 9))
columns = ["Low-light", "Gamma", "CLAHE",
           "Multinex", "Multinex-Nano", "Ground truth"]

for i, dataset in enumerate(datasets):
    candidates = sorted(
        [r for r in details
         if r["Dataset"] == dataset
         and r["Method"] == "Multinex"],
        key=lambda r: float(r["PSNR"])
    )

    # Select a near-median PSNR sample.
    sample = candidates[len(candidates) // 2]["Image"]
    input_dir, gt_dir = paths[dataset]

    image_paths = [Path(input_dir) / sample]

    for method in methods:
        if method in ["Gamma", "CLAHE"]:
            folder = (Path("results/course_baselines")
                      / method / dataset)
        else:
            tag = dataset.replace("LOL-v", "LOLv")
            folder = Path("results") / f"{method}_{tag}"

        matches = list(folder.rglob(sample))
        if len(matches) != 1:
            raise RuntimeError(
                f"Image matching error: {folder}/{sample}"
            )
        image_paths.append(matches[0])

    image_paths.append(Path(gt_dir) / sample)

    for j, path in enumerate(image_paths):
        ax = axes[i, j]
        ax.imshow(read_rgb(path))
        ax.axis("off")

        if i == 0:
            ax.set_title(columns[j], fontsize=13)

    axes[i, 0].text(
        0.5, -0.06, f"{dataset}: {sample}",
        transform=axes[i, 0].transAxes,
        ha="center", va="top", fontsize=10
    )

    print(f"Selected sample: {dataset} | {sample}")

fig.tight_layout()
save_figure(fig, "03_visual_comparison")

print("All figures generated successfully!")
