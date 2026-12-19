import os
import csv
import gc
import numpy as np
import torch
import cv2

from pathlib import Path
from thop import profile
from basicsr.utils.options import parse
from basicsr.models import create_model

# Fixed benchmark settings
WARMUP = 30
REPEATS = 100
DEVICE = "cuda:0"

torch.backends.cudnn.benchmark = False

models = {
    "Multinex": (
        "Options/Multinex_LOL-v1.yaml",
        "pretrained_weights/Multinex_LOL-v1.pth"
    ),
    "Multinex-Nano": (
        "Options/Multinex-Nano_LOL-v1.yaml",
        "pretrained_weights/Multinex-Nano_LOL-v1.pth"
    )
}

# Use the same real test image for both models
img_path = "data/LOLv1/Test/input/23.png"
img = cv2.imread(img_path)

if img is None:
    raise RuntimeError("Test image not found")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = img.astype(np.float32) / 255.0

x_cpu = torch.from_numpy(img)
x_cpu = x_cpu.permute(2, 0, 1).unsqueeze(0)
x_cpu = x_cpu.contiguous()

height, width = x_cpu.shape[-2:]

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Input size:", height, "x", width)
print("Batch size: 1")
print("Precision: FP32")
print("Warmup:", WARMUP)
print("Repeats:", REPEATS)

rows = []

for name, (config, weights) in models.items():

    print("\n" + "=" * 60)
    print("Testing:", name)

    gc.collect()
    torch.cuda.empty_cache()

    opt = parse(config, is_train=False)
    opt["dist"] = False

    wrapper = create_model(opt)
    model = wrapper.net_g

    if hasattr(model, "module"):
        model = model.module

    del wrapper

    checkpoint = torch.load(
        weights, map_location="cpu"
    )

    state = checkpoint["params"]

    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
    }

    model.load_state_dict(state, strict=True)
    del checkpoint, state

    model = model.to(DEVICE).float().eval()
    x = x_cpu.to(DEVICE)

    # Exact parameter count
    params = sum(
        p.numel() for p in model.parameters()
    )

    weight_kb = os.path.getsize(weights) / 1024

    # GPU warmup
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)

    torch.cuda.synchronize()

    # Peak allocated GPU memory
    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        model(x)

    torch.cuda.synchronize()

    peak_mb = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    # CUDA event timing
    starts = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPEATS)
    ]

    ends = [
        torch.cuda.Event(enable_timing=True)
        for _ in range(REPEATS)
    ]

    with torch.inference_mode():
        for i in range(REPEATS):
            starts[i].record()
            model(x)
            ends[i].record()

    torch.cuda.synchronize()

    times = np.array([
        s.elapsed_time(e)
        for s, e in zip(starts, ends)
    ])

    latency = float(times.mean())
    latency_std = float(times.std())
    fps = 1000.0 / latency

    # Estimate computational complexity
    macs = float("nan")

    try:
        with torch.no_grad():
            macs, _ = profile(
                model,
                inputs=(x,),
                verbose=False
            )
    except Exception as e:
        print("THOP profiling warning:", e)

    gmacs = macs / 1e9
    gflops = 2 * macs / 1e9

    print(f"Parameters: {params:,}")
    print(f"Parameters (K): {params/1000:.4f}")
    print(f"Weight size (KB): {weight_kb:.4f}")
    print(f"GMACs: {gmacs:.6f}")
    print(f"Approx. GFLOPs: {gflops:.6f}")
    print(f"Latency (ms): {latency:.4f}")
    print(f"Latency std (ms): {latency_std:.4f}")
    print(f"FPS: {fps:.4f}")
    print(f"Peak memory (MB): {peak_mb:.4f}")

    rows.append({
        "Model": name,
        "Height": height,
        "Width": width,
        "Params": params,
        "Weight_KB": weight_kb,
        "GMACs": gmacs,
        "Approx_GFLOPs": gflops,
        "Latency_ms": latency,
        "Latency_std_ms": latency_std,
        "FPS": fps,
        "Peak_memory_MB": peak_mb
    })

    del model, x
    gc.collect()
    torch.cuda.empty_cache()

# Save benchmark results
output = Path(
    "results/course_metrics/model_complexity.csv"
)

with output.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved:", output)
print("All complexity experiments completed!")
