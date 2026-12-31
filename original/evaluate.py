import sys
import json
import contextlib
import io
import numpy as np
import torch
from pathlib import Path
from skimage.metrics import structural_similarity

BASE = Path("./backup")
EXP = BASE / "experiments" / "mred_l1_ssim_v1"

DATA = BASE / "full_dicom_5_epoch_experiment/paired_4000_patches"

BASELINE_PATH = (
    BASE / "full_dicom_5_epoch_experiment/full_precision_run/"
    "checkpoints/mred_4000patch_epoch035.pt"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sys.path.insert(0, str(EXP))
from MREDnet import VSSM

X_val = np.load(DATA / "X_val.npy")
Y_val = np.load(DATA / "Y_val.npy")


def load_model(path):
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True
    )
    model = VSSM(**checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


def evaluate(model, batch_size=4):
    mae_values, mse_values, psnr_values, ssim_values = [], [], [], []

    with torch.inference_mode():
        for start in range(0, len(X_val), batch_size):
            xb = torch.from_numpy(
                X_val[start:start + batch_size]
            ).to(device)

            with contextlib.redirect_stdout(io.StringIO()):
                prediction = model(xb).float().cpu().numpy()

            targets = Y_val[start:start + batch_size]

            if not np.isfinite(prediction).all():
                raise ValueError("Model produced non-finite predictions.")

            for pred, target in zip(prediction, targets):
                pred = pred[0].astype(np.float64)
                target = target[0].astype(np.float64)

                error = pred - target
                mse = float(np.mean(error ** 2))

                mae_values.append(float(np.mean(np.abs(error))))
                mse_values.append(mse)
                psnr_values.append(
                    10 * np.log10(4.0 / max(mse, 1e-12))
                )
                ssim_values.append(
                    structural_similarity(
                        target, pred, data_range=2.0
                    )
                )

    return {
        "MAE": float(np.mean(mae_values)),
        "RMSE_global": float(np.sqrt(np.mean(mse_values))),
        "PSNR_mean_dB": float(np.mean(psnr_values)),
        "SSIM_mean": float(np.mean(ssim_values)),
        "patches": len(mae_values),
    }


print("Loading baseline...")
baseline_model = load_model(BASELINE_PATH)
baseline_results = evaluate(baseline_model)

print(json.dumps(baseline_results, indent=2))
