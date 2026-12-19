from pathlib import Path
import csv
import numpy as np
import torch
import lpips
from Enhancement import utils

datasets = {
    "LOL-v1": ("data/LOLv1/Test/target", 15),
    "LOL-v2-real": ("data/LOLv2/Real_captured/Test/Normal", 100),
    "LOL-v2-synthetic": ("data/LOLv2/Synthetic/Test/Normal", 100),
}

methods = ["Gamma", "CLAHE", "Multinex", "Multinex-Nano"]

device = "cuda" if torch.cuda.is_available() else "cpu"
lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

output = Path("results/course_metrics")
output.mkdir(parents=True, exist_ok=True)

details = []
summary = []

def load_image(path):
    return np.float32(utils.load_img(str(path))) / 255.0

def to_tensor(img):
    return (
        torch.from_numpy(np.ascontiguousarray(img))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device) * 2.0 - 1.0
    )

def index_images(folder):
    files = list(Path(folder).rglob("*.png"))
    mapping = {p.name: p for p in files}
    if len(mapping) != len(files):
        raise RuntimeError(f"Duplicate filenames: {folder}")
    return mapping

for dataset, (gt_dir, expected) in datasets.items():
    targets = index_images(gt_dir)

    if len(targets) != expected:
        raise RuntimeError(f"Wrong target count: {dataset}")

    for method in methods:
        if method in ["Gamma", "CLAHE"]:
            pred_dir = Path("results/course_baselines") / method / dataset
        else:
            tag = dataset.replace("LOL-v", "LOLv")
            pred_dir = Path("results") / f"{method}_{tag}"

        predictions = index_images(pred_dir)

        if set(predictions) != set(targets):
            raise RuntimeError(
                f"Filename mismatch: {method}, {dataset}\n"
                f"Missing: {sorted(set(targets)-set(predictions))[:5]}\n"
                f"Extra: {sorted(set(predictions)-set(targets))[:5]}"
            )

        scores = []

        for name in sorted(targets):
            gt = load_image(targets[name])
            pred = load_image(predictions[name])

            if pred.shape != gt.shape:
                raise RuntimeError(f"Shape mismatch: {name}")

            p = float(utils.PSNR(pred, gt, False))
            s = float(utils.calculate_ssim(
                pred, gt, border=0, gtmean=False
            ))

            with torch.inference_mode():
                l = float(lpips_fn(
                    to_tensor(pred), to_tensor(gt)
                ).item())

            scores.append([p, s, l])
            details.append([dataset, method, name, p, s, l])

        p, s, l = np.mean(scores, axis=0)

        summary.append([
            dataset, method, len(scores), p, s, l
        ])

        print(
            f"{dataset:18s} | {method:15s} | "
            f"N={len(scores):3d} | PSNR={p:.4f} | "
            f"SSIM={s:.4f} | LPIPS={l:.6f}",
            flush=True
        )

with open(output / "per_image_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Dataset", "Method", "Image", "PSNR", "SSIM", "LPIPS"
    ])
    writer.writerows(details)

with open(output / "summary_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Dataset", "Method", "Count", "PSNR", "SSIM", "LPIPS"
    ])
    writer.writerows(summary)

print(f"Total evaluated images: {len(details)}")
print("All evaluations completed!")
