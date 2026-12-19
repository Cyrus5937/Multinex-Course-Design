import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

out = Path("results/course_figures")
out.mkdir(parents=True, exist_ok=True)

metrics = pd.read_csv(
    "results/course_metrics/summary_metrics.csv"
)

complexity = pd.read_csv(
    "results/course_metrics/model_complexity.csv"
).set_index("Model")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

# Figure 4: normalized resource consumption
columns = [
    "Params",
    "Weight_KB",
    "GMACs",
    "Latency_ms",
    "Peak_memory_MB"
]

labels = [
    "Parameters",
    "Weight size",
    "MACs",
    "Latency",
    "Peak memory"
]

ratio = (
    complexity.loc["Multinex-Nano", columns]
    / complexity.loc["Multinex", columns]
    * 100
).astype(float).values

fig, ax = plt.subplots(figsize=(9, 4.8))

x = np.arange(len(labels))
w = 0.34

ax.bar(
    x-w/2, np.ones(len(x))*100, w,
    label="Multinex", color="#64748B"
)

bars = ax.bar(
    x+w/2, ratio, w,
    label="Multinex-Nano", color="#0D9488"
)

ax.bar_label(
    bars, fmt="%.2f%%", padding=4
)

ax.set_xticks(x, labels)
ax.set_ylabel("Relative resource consumption (%)")
ax.set_ylim(0, 120)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        out / f"04_complexity_comparison.{ext}",
        dpi=300, bbox_inches="tight"
    )

plt.close(fig)

# Figure 5: quality-efficiency trade-off
fig, ax = plt.subplots(figsize=(7, 5))

datasets = [
    "LOL-v1",
    "LOL-v2-real",
    "LOL-v2-synthetic"
]

colors = ["#2563EB", "#0D9488", "#D97706"]

for dataset, color in zip(datasets, colors):

    xs, ys = [], []

    for model in ["Multinex-Nano", "Multinex"]:

        latency = complexity.loc[
            model, "Latency_ms"
        ]

        psnr = metrics.loc[
            (metrics["Dataset"] == dataset)
            & (metrics["Method"] == model),
            "PSNR"
        ].iloc[0]

        xs.append(latency)
        ys.append(psnr)

    ax.plot(
        xs, ys, "--",
        color=color,
        label=dataset,
        alpha=0.8
    )

    ax.scatter(
        xs[0], ys[0],
        color=color, marker="o", s=80
    )

    ax.scatter(
        xs[1], ys[1],
        color=color, marker="s", s=80
    )

ax.set_xscale("log")
ax.set_xlabel("Inference latency (ms)")
ax.set_ylabel("PSNR (dB)")
ax.set_title("Quality-Efficiency Trade-off")
ax.set_xlim(0.45, 65)
ax.set_ylim(18, 27)
ax.grid(alpha=0.2)
ax.legend(frameon=False)

ax.text(0.75, 25.8, "Multinex-Nano", ha="center")
ax.text(34.15, 25.8, "Multinex", ha="center")

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(
        out / f"05_quality_efficiency_tradeoff.{ext}",
        dpi=300, bbox_inches="tight"
    )

plt.close(fig)

print("All trade-off figures generated successfully!")
