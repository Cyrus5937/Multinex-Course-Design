from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# Load measured image quality metrics
metrics = pd.read_csv(
    "results/course_metrics/per_image_metrics.csv"
)

# Selected representative failure cases
cases = [
    ("LOL-v1", "493.png"),
    ("LOL-v1", "780.png"),
    ("LOL-v2-real", "00763.png"),
    ("LOL-v2-real", "00729.png"),
    ("LOL-v2-synthetic", "r1694427et.png"),
    ("LOL-v2-synthetic", "r12946364t.png"),
]

datasets = {
    "LOL-v1": "data/LOLv1/Test/input",
    "LOL-v2-real": "data/LOLv2/Real_captured/Test/Low",
    "LOL-v2-synthetic": "data/LOLv2/Synthetic/Test/Low",
}

methods = [
    "Gamma", "CLAHE", "Multinex", "Multinex-Nano"
]

columns = [
    "Input", "Gamma", "CLAHE",
    "Multinex", "Multinex-Nano", "GT"
]

def find_image(folder, sample):
    matches = list(Path(folder).rglob(sample))
    if len(matches) != 1:
        raise RuntimeError(
            f"Image matching error: {folder}/{sample}"
        )
    return matches[0]

def find_gt(input_dir, sample):
    normal_path = Path(input_dir).parent / "Normal" / sample
    if normal_path.is_file():
        return normal_path

    parent = Path(input_dir).parent
    candidates = [
        "target", "Target", "high", "High", "GT", "gt"
    ]
    for name in candidates:
        path = parent / name / sample
        if path.is_file():
            return path
    raise RuntimeError(f"GT not found: {parent}/{sample}")

fig, axes = plt.subplots(
    6, 6, figsize=(19, 15)
)

for i, (dataset, sample) in enumerate(cases):

    input_dir = datasets[dataset]
    paths = [find_image(input_dir, sample)]

    for method in methods:
        if method in ["Gamma", "CLAHE"]:
            folder = (
                Path("results/course_baselines")
                / method / dataset
            )
        else:
            tag = dataset.replace("LOL-v", "LOLv")
            folder = Path("results") / f"{method}_{tag}"

        paths.append(find_image(folder, sample))

    paths.append(find_gt(input_dir, sample))

    for j, path in enumerate(paths):
        ax = axes[i, j]
        ax.imshow(Image.open(path).convert("RGB"))
        ax.axis("off")

        if i == 0:
            ax.set_title(
                columns[j], fontsize=14,
                fontweight="bold"
            )

        if 1 <= j <= 4:
            row = metrics[
                (metrics["Dataset"] == dataset)
                & (metrics["Method"] == methods[j-1])
                & (metrics["Image"] == sample)
            ]

            if len(row) == 1:
                psnr = row.iloc[0]["PSNR"]
                ax.text(
                    0.5, -0.04,
                    f"PSNR: {psnr:.2f} dB",
                    transform=ax.transAxes,
                    ha="center", va="top",
                    fontsize=11
                )

    axes[i, 0].text(
        0.5, -0.04,
        f"{dataset}\n{sample}",
        transform=axes[i, 0].transAxes,
        ha="center", va="top",
        fontsize=10
    )

    print(f"Completed: {dataset} | {sample}")

fig.tight_layout(h_pad=2.0, w_pad=0.5)

output = Path("results/course_figures")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output / "06_failure_cases.png",
    dpi=300, bbox_inches="tight"
)

fig.savefig(
    output / "06_failure_cases.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("All failure case figures generated successfully!")
