from pathlib import Path
import cv2
import numpy as np

# Standard benchmark test datasets
datasets = {
    "LOL-v1": "data/LOLv1/Test/input",
    "LOL-v2-real": "data/LOLv2/Real_captured/Test/Low",
    "LOL-v2-synthetic": "data/LOLv2/Synthetic/Test/Low",
}

# Fixed baseline parameters
gamma = 0.5
lut = np.array([
    255 * (i / 255.0) ** gamma
    for i in range(256)
], dtype=np.uint8)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

def gamma_correction(img):
    return cv2.LUT(img, lut)

def clahe_enhancement(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

methods = {
    "Gamma": gamma_correction,
    "CLAHE": clahe_enhancement,
}

total = 0

for dataset, folder in datasets.items():
    files = sorted(Path(folder).glob("*.png"))
    if not files:
        raise RuntimeError(f"No images found: {folder}")

    for method, enhance in methods.items():
        output = Path("results/course_baselines") / method / dataset
        output.mkdir(parents=True, exist_ok=True)

        for file in files:
            img = cv2.imread(str(file))
            if img is None:
                raise RuntimeError(f"Cannot read: {file}")

            enhanced = enhance(img)

            if not cv2.imwrite(str(output / file.name), enhanced):
                raise RuntimeError(f"Cannot save: {file.name}")

        total += len(files)
        print(f"{method} | {dataset} | {len(files)} images | DONE")

print(f"Total enhanced images: {total}")
print("All baseline experiments completed!")
