# Notebook cell 1719 (zero-based)
import os
import torch
import sys

PROJECT = "work"

CODE_PATH = "resunet"
CHECKPOINT = os.path.join(
    PROJECT, "checkpoints", "ResUNet_best.pth"
)

sys.path.insert(0, CODE_PATH)

from MREDNet_ResUNet import MREDNet_ResUNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MREDNet_ResUNet(
    in_channels=1,
    base_channels=32
).to(device)

state = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state)
model.eval()

print("MODEL LOADED SUCCESSFULLY")
print("Device:", device)
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Checkpoint:", CHECKPOINT)
print("Training mode:", model.training)

import pandas as pd
test_df=pd.read_csv("work/dataset/metadata/test_slices.csv")
# Notebook cell 1720 (zero-based)
import numpy as np

def preprocess_hu(image):
    image = np.clip(image, -1000, 300)
    image = (image - (-1000)) / (300 - (-1000))
    image = image * 2.0 - 1.0
    return image.astype(np.float32)


def extract_patches(image, patch_size=64, stride=32):
    patches = []
    positions = []

    height, width = image.shape

    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):
            patches.append(
                image[y:y+patch_size, x:x+patch_size]
            )
            positions.append((y, x))

    return np.asarray(patches), positions


def reconstruct_image(predictions, positions, image_shape):
    reconstructed = np.zeros(image_shape, dtype=np.float32)
    count = np.zeros(image_shape, dtype=np.float32)

    for patch, (y, x) in zip(predictions, positions):
        reconstructed[y:y+64, x:x+64] += patch
        count[y:y+64, x:x+64] += 1

    assert np.all(count > 0)

    return reconstructed / count


print("PREPROCESSING FUNCTIONS READY")
print("Patch size: 64 × 64")
print("Stride: 32")
print("Patches per 512 × 512 image: 225")

# Notebook cell 1721 (zero-based)
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.ndimage import gaussian_filter

def calculate_psnr(reference, prediction):
    return peak_signal_noise_ratio(
        reference, prediction, data_range=1.0
    )


def calculate_ssim(reference, prediction):
    return structural_similarity(
        reference, prediction, data_range=1.0
    )


def calculate_rmse(reference, prediction):
    return float(np.sqrt(np.mean((reference - prediction) ** 2)))


def calculate_vif(reference, prediction):
    ref = reference.astype(np.float64)
    pred = prediction.astype(np.float64)

    sigma_nsq = 2.0

    num = 0.0
    den = 0.0

    for scale in range(4):
        if scale > 0:
            ref = gaussian_filter(ref, sigma=1)[::2, ::2]
            pred = gaussian_filter(pred, sigma=1)[::2, ::2]

        mu_ref = gaussian_filter(ref, sigma=1.0)
        mu_pred = gaussian_filter(pred, sigma=1.0)

        sigma_ref_sq = gaussian_filter(ref ** 2, sigma=1.0) - mu_ref ** 2
        sigma_pred_sq = gaussian_filter(pred ** 2, sigma=1.0) - mu_pred ** 2
        sigma_cross = gaussian_filter(ref * pred, sigma=1.0) - mu_ref * mu_pred

        sigma_ref_sq = np.maximum(sigma_ref_sq, 0)
        sigma_pred_sq = np.maximum(sigma_pred_sq, 0)

        g = sigma_cross / (sigma_ref_sq + 1e-10)
        sv_sq = sigma_pred_sq - g * sigma_cross

        g[sigma_ref_sq < 1e-10] = 0
        sv_sq[sigma_ref_sq < 1e-10] = sigma_pred_sq[sigma_ref_sq < 1e-10]
        g[sigma_pred_sq < 1e-10] = 0
        sv_sq[sigma_pred_sq < 1e-10] = 0
        sv_sq = np.maximum(sv_sq, 1e-10)

        num += np.sum(
            np.log10(1 + (g ** 2) * sigma_ref_sq / (sv_sq + sigma_nsq))
        )

        den += np.sum(
            np.log10(1 + sigma_ref_sq / sigma_nsq)
        )

    return float(num / den) if den > 0 else np.nan


print("PSNR, SSIM, RMSE and VIF functions are ready.")

# Notebook cell 1722 (zero-based)
import os
import pandas as pd
import torch

BASE = "data"

SERIES = {
    "5%": "SE24",
    "10%": "SE19",
    "25%": "SE14",
    "50%": "SE9",
    "100%": "SE4"
}

RESULTS_DIR = os.path.join(PROJECT, "results")
VISUAL_DIR = os.path.join(RESULTS_DIR, "visualizations")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(VISUAL_DIR, exist_ok=True)

BATCH_SIZE = 32
PATCH_SIZE = 64
STRIDE = 32

print("INFERENCE CONFIGURATION")
print("-" * 40)
print("Test slices:", len(test_df))
print("Input dose levels:", ["5%", "10%", "25%", "50%"])
print("Reference:", "100% FBP")
print("Total input images:", len(test_df) * 4)
print("Batch size:", BATCH_SIZE)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("Results directory:", RESULTS_DIR)

# Notebook cell 1724 (zero-based)
import os
import time
import numpy as np
import pandas as pd
import pydicom
import torch

all_results = []

start_time = time.time()

for idx, row in test_df.iterrows():

    filename = row["filename"]

    # Load full-dose reference
    reference_path = os.path.join(BASE, "SE4", filename)
    ref_ds = pydicom.dcmread(reference_path)

    reference_hu = (
        ref_ds.pixel_array.astype(np.float32)
        * float(ref_ds.RescaleSlope)
        + float(ref_ds.RescaleIntercept)
    )

    reference = preprocess_hu(reference_hu)
    reference_01 = np.clip((reference + 1) / 2, 0, 1)

    for dose in ["5%", "10%", "25%", "50%"]:

        input_path = os.path.join(BASE, SERIES[dose], filename)
        ds = pydicom.dcmread(input_path)

        input_hu = (
            ds.pixel_array.astype(np.float32)
            * float(ds.RescaleSlope)
            + float(ds.RescaleIntercept)
        )

        input_image = preprocess_hu(input_hu)

        patches, positions = extract_patches(
            input_image, PATCH_SIZE, STRIDE
        )

        patch_tensor = torch.from_numpy(
            patches[:, None]
        ).to(device)

        predictions = []

        with torch.inference_mode():
            for batch_start in range(0, len(patch_tensor), BATCH_SIZE):

                batch = patch_tensor[
                    batch_start:batch_start+BATCH_SIZE
                ]

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(device.type == "cuda")
                ):
                    output = model(batch)

                predictions.append(
                    output.float().cpu().numpy()[:, 0]
                )

        predictions = np.concatenate(predictions, axis=0)

        denoised = reconstruct_image(
            predictions, positions, input_image.shape
        )

        denoised_01 = np.clip((denoised + 1) / 2, 0, 1)
        input_01 = np.clip((input_image + 1) / 2, 0, 1)

        all_results.append({
            "filename": filename,
            "instance": int(row["instance"]),
            "dose": dose,

            "input_psnr": calculate_psnr(
                reference_01, input_01
            ),
            "denoised_psnr": calculate_psnr(
                reference_01, denoised_01
            ),

            "input_ssim": calculate_ssim(
                reference_01, input_01
            ),
            "denoised_ssim": calculate_ssim(
                reference_01, denoised_01
            ),

            "input_rmse": calculate_rmse(
                reference_01, input_01
            ),
            "denoised_rmse": calculate_rmse(
                reference_01, denoised_01
            ),

            "input_vif": calculate_vif(
                reference_01, input_01
            ),
            "denoised_vif": calculate_vif(
                reference_01, denoised_01
            )
        })

    completed = idx + 1

    if completed % 10 == 0:
        elapsed = time.time() - start_time
        print(
            f"Completed {completed}/142 slices | "
            f"Images evaluated: {len(all_results)}/568 | "
            f"Elapsed: {elapsed/60:.2f} minutes"
        )

# Save results
results_df = pd.DataFrame(all_results)

OUTPUT_CSV = os.path.join(
    RESULTS_DIR,
    "ResUNet_CrossDose_142_Test_Results.csv"
)

results_df.to_csv(OUTPUT_CSV, index=False)

print("\nCOMPLETE EVALUATION FINISHED!")
print("Total evaluated images:", len(results_df))
print("Saved:", OUTPUT_CSV)
print("Total time:", round((time.time()-start_time)/60, 2), "minutes")

# Notebook cell 1725 (zero-based)
import pandas as pd
import numpy as np
import os

RESULTS_CSV = os.path.join(
    RESULTS_DIR,
    "ResUNet_CrossDose_142_Test_Results.csv"
)

results_df = pd.read_csv(RESULTS_CSV)

metrics = ["psnr", "ssim", "rmse", "vif"]

summary_rows = []

for dose in ["5%", "10%", "25%", "50%"]:

    subset = results_df[results_df["dose"] == dose]

    row = {
        "Dose": dose,
        "Slices": len(subset)
    }

    for metric in metrics:

        input_col = f"input_{metric}"
        denoised_col = f"denoised_{metric}"

        row[f"Input {metric.upper()}"] = (
            f"{subset[input_col].mean():.4f} ± "
            f"{subset[input_col].std():.4f}"
        )

        row[f"ResUNet {metric.upper()}"] = (
            f"{subset[denoised_col].mean():.4f} ± "
            f"{subset[denoised_col].std():.4f}"
        )

        if metric in ["psnr", "ssim"]:
            improvement = (
                subset[denoised_col].mean()
                - subset[input_col].mean()
            )
        else:
            improvement = (
                subset[input_col].mean()
                - subset[denoised_col].mean()
            )

        row[f"{metric.upper()} Improvement"] = improvement

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

SUMMARY_CSV = os.path.join(
    RESULTS_DIR,
    "ResUNet_CrossDose_Quantitative_Summary.csv"
)

summary_df.to_csv(SUMMARY_CSV, index=False)

print("RESEARCH PAPER QUANTITATIVE RESULTS")
print("=" * 90)

print(summary_df)

print("\nSaved:", SUMMARY_CSV)

# Notebook cell 1733 (zero-based)
import os
import time
import numpy as np
import pandas as pd
import pydicom
import torch

dose_times = []
timing_results = []

# Warm-up GPU
dummy = torch.zeros(32, 1, 64, 64, device=device)

with torch.inference_mode():
    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(device.type == "cuda")
    ):
        _ = model(dummy)

if device.type == "cuda":
    torch.cuda.synchronize()

del dummy

print("DOSE-WISE TESTING TIME BENCHMARK")
print("=" * 65)

for dose in ["5%", "10%", "25%", "50%"]:

    series = SERIES[dose]
    dose_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.synchronize()

    for idx, row in test_df.iterrows():

        filename = row["filename"]

        # Full-dose reference
        ref_ds = pydicom.dcmread(
            os.path.join(BASE, "SE4", filename)
        )

        reference_hu = (
            ref_ds.pixel_array.astype(np.float32)
            * float(ref_ds.RescaleSlope)
            + float(ref_ds.RescaleIntercept)
        )

        reference = preprocess_hu(reference_hu)
        reference = np.clip((reference + 1) / 2, 0, 1)

        # Dose-level input
        ds = pydicom.dcmread(
            os.path.join(BASE, series, filename)
        )

        input_hu = (
            ds.pixel_array.astype(np.float32)
            * float(ds.RescaleSlope)
            + float(ds.RescaleIntercept)
        )

        input_image = preprocess_hu(input_hu)

        patches, positions = extract_patches(
            input_image, PATCH_SIZE, STRIDE
        )

        patch_tensor = torch.from_numpy(
            patches[:, None]
        ).to(device)

        predictions = []

        with torch.inference_mode():

            for start in range(0, len(patch_tensor), BATCH_SIZE):

                batch = patch_tensor[
                    start:start + BATCH_SIZE
                ]

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(device.type == "cuda")
                ):
                    output = model(batch)

                predictions.append(
                    output.float().cpu().numpy()[:, 0]
                )

        predictions = np.concatenate(predictions)

        denoised = reconstruct_image(
            predictions,
            positions,
            input_image.shape
        )

        denoised = np.clip((denoised + 1) / 2, 0, 1)
        input_01 = np.clip((input_image + 1) / 2, 0, 1)

        # Calculate all four evaluation metrics
        calculate_psnr(reference, denoised)
        calculate_ssim(reference, denoised)
        calculate_rmse(reference, denoised)
        calculate_vif(reference, denoised)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - dose_start

    dose_times.append(elapsed)

    timing_results.append({
        "Dose": dose,
        "Test_Slices": len(test_df),
        "Total_Time_sec": elapsed,
        "Time_per_Slice_sec": elapsed / len(test_df),
        "Slices_per_Second": len(test_df) / elapsed
    })

    print(
        f"{dose} dose | "
        f"142 slices | "
        f"{elapsed:.2f} seconds | "
        f"{elapsed/60:.2f} minutes | "
        f"{elapsed/142:.4f} sec/slice"
    )

# Final summary
timing_df = pd.DataFrame(timing_results)

total_time = sum(dose_times)

print("\n" + "=" * 65)
print("FINAL TESTING TIME SUMMARY")
print("=" * 65)

print(timing_df)

print(f"\nTotal images: {len(test_df) * 4}")
print(f"Total testing time: {total_time:.2f} seconds")
print(f"Total testing time: {total_time/60:.2f} minutes")
print(f"Average time per image: {total_time/568:.4f} seconds")

# Save timing results
TIMING_CSV = os.path.join(
    RESULTS_DIR,
    "ResUNet_DoseWise_Testing_Time.csv"
)

timing_df.to_csv(TIMING_CSV, index=False)

print("\nTiming results saved:", TIMING_CSV)

