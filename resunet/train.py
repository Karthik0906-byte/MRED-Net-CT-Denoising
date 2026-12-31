import os
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Training requires a CUDA GPU.")
for folder in ("metadata","patches"):
    os.makedirs("work/dataset/"+folder, exist_ok=True)
if os.path.exists("work/checkpoints/ResUNet_best.pth"):
    raise FileExistsError("Use a fresh work directory for a new run.")
# Notebook cell 1677 (zero-based)
import os
import pydicom
import pandas as pd

LOCAL = "data"

records = []
errors = []

print("========== LOCAL DICOM VERIFICATION ==========")

for instance in range(21, 871):

    filename = f"IM{instance-1}"

    input_path = os.path.join(LOCAL, "SE19", filename)
    target_path = os.path.join(LOCAL, "SE4", filename)

    try:
        inp = pydicom.dcmread(input_path, stop_before_pixels=True)
        tgt = pydicom.dcmread(target_path, stop_before_pixels=True)

        input_shape = (inp.Rows, inp.Columns)
        target_shape = (tgt.Rows, tgt.Columns)

        input_z = float(inp.ImagePositionPatient[2])
        target_z = float(tgt.ImagePositionPatient[2])

        if input_shape != target_shape:
            errors.append((instance, "Dimension mismatch"))
            continue

        if abs(input_z - target_z) > 0.001:
            errors.append((instance, "Position mismatch"))
            continue

        records.append({
            "instance": instance,
            "filename": filename,
            "input_path": input_path,
            "target_path": target_path,
            "rows": inp.Rows,
            "columns": inp.Columns,
            "z_position": input_z
        })

    except Exception as e:
        errors.append((instance, str(e)))

pair_df = pd.DataFrame(records)

print("Expected pairs:", 850)
print("Verified pairs:", len(pair_df))
print("Errors:", len(errors))

if len(pair_df) == 850 and len(errors) == 0:

    output_path = (
        "work/"
        "dataset/metadata/selected_850_slices.csv"
    )

    pair_df.to_csv(output_path, index=False)

    print("\nSUCCESS: All 850 pairs verified!")
    print("Dimensions:", pair_df["rows"].unique(),
          "x", pair_df["columns"].unique())
    print("Metadata saved:", output_path)

else:
    print("\nVerification incomplete.")
    print("First errors:", errors[:10])

assert len(pair_df)==850 and not errors and set(pair_df.rows)=={512} and set(pair_df["columns"])=={512}
# Notebook cell 1678 (zero-based)
import os
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT = "work"

CSV_PATH = os.path.join(
    PROJECT, "dataset", "metadata", "selected_850_slices.csv"
)

df = pd.read_csv(CSV_PATH)

print("========== CREATING 708/142 SPLIT ==========")

train_df, test_df = train_test_split(
    df,
    train_size=708,
    test_size=142,
    random_state=42,
    shuffle=True
)

train_df = train_df.sort_values("instance").reset_index(drop=True)
test_df = test_df.sort_values("instance").reset_index(drop=True)

train_df["split"] = "train"
test_df["split"] = "test"

split_df = pd.concat(
    [train_df, test_df],
    ignore_index=True
).sort_values("instance")

train_path = os.path.join(
    PROJECT, "dataset", "metadata", "train_slices.csv"
)

test_path = os.path.join(
    PROJECT, "dataset", "metadata", "test_slices.csv"
)

combined_path = os.path.join(
    PROJECT, "dataset", "metadata", "final_850_slice_split.csv"
)

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)
split_df.to_csv(combined_path, index=False)

print("\nTraining slices:", len(train_df))
print("Testing slices:", len(test_df))
print("Total slices:", len(split_df))

print("\nOverlap:", len(
    set(train_df["instance"]) & set(test_df["instance"])
))

print("\nTraining slice examples:")
print(train_df["instance"].head(10).tolist())

print("\nTesting slice examples:")
print(test_df["instance"].head(10).tolist())

print("\nSaved files:")
print(train_path)
print(test_path)
print(combined_path)

print("\nSUCCESS: Split created and saved.")

# Notebook cell 1681 (zero-based)
import os
import numpy as np
import pandas as pd
import pydicom
from tqdm.auto import tqdm

PROJECT = "work"
LOCAL = "data"

train_df = pd.read_csv(
    os.path.join(PROJECT, "dataset/metadata/train_slices.csv")
)

PATCH_SIZE = 64
HU_MIN = -1000.0
HU_MAX = 300.0

X_patches = []
Y_patches = []

print("========== EXTRACTING TRAINING PATCHES ==========")

for _, row in tqdm(train_df.iterrows(), total=len(train_df)):

    filename = row["filename"]

    input_path = os.path.join(LOCAL, "SE19", filename)
    target_path = os.path.join(LOCAL, "SE4", filename)

    input_ds = pydicom.dcmread(input_path)
    target_ds = pydicom.dcmread(target_path)

    input_hu = (
        input_ds.pixel_array.astype(np.float32)
        * float(input_ds.RescaleSlope)
        + float(input_ds.RescaleIntercept)
    )

    target_hu = (
        target_ds.pixel_array.astype(np.float32)
        * float(target_ds.RescaleSlope)
        + float(target_ds.RescaleIntercept)
    )

    input_hu = np.clip(input_hu, HU_MIN, HU_MAX)
    target_hu = np.clip(target_hu, HU_MIN, HU_MAX)

    input_norm = 2.0 * (input_hu - HU_MIN) / (HU_MAX - HU_MIN) - 1.0
    target_norm = 2.0 * (target_hu - HU_MIN) / (HU_MAX - HU_MIN) - 1.0

    for y in range(0, 512, PATCH_SIZE):
        for x in range(0, 512, PATCH_SIZE):

            X_patches.append(
                input_norm[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            )

            Y_patches.append(
                target_norm[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            )

X_train = np.asarray(X_patches, dtype=np.float32)[:, None, :, :]
Y_train = np.asarray(Y_patches, dtype=np.float32)[:, None, :, :]

print("\n========== TRAINING PATCH SUMMARY ==========")
print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)
print("Expected patches:", 45312)

PATCH_DIR = os.path.join(PROJECT, "dataset", "patches")

np.save(os.path.join(PATCH_DIR, "X_train.npy"), X_train)
np.save(os.path.join(PATCH_DIR, "Y_train.npy"), Y_train)

print("\nTraining patches saved successfully!")

# Notebook cell 1683 (zero-based)
import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

PROJECT = "work"

PATCH_DIR = os.path.join(PROJECT, "dataset", "patches")

# Load training patches
X = np.load(os.path.join(PATCH_DIR, "X_train.npy"))
Y = np.load(os.path.join(PATCH_DIR, "Y_train.npy"))

# Split by slice, not randomly by patch
train_slices = pd.read_csv(
    os.path.join(PROJECT, "dataset/metadata/train_slices.csv")
)

train_ids, val_ids = train_test_split(
    train_slices["instance"].tolist(),
    test_size=0.10,
    random_state=SEED,
    shuffle=True
)

# Map each slice to its 64 patches
train_indices = np.concatenate([
    np.arange(i * 64, (i + 1) * 64)
    for i in range(len(train_ids))
])

val_indices = np.concatenate([
    np.arange(i * 64, (i + 1) * 64)
    for i in range(len(val_ids))
])

# Note: indices must correspond to the sorted train_slices order.
ordered_ids = train_slices["instance"].tolist()
train_indices = np.concatenate([
    np.arange(ordered_ids.index(i) * 64,
              (ordered_ids.index(i) + 1) * 64)
    for i in train_ids
])
val_indices = np.concatenate([
    np.arange(ordered_ids.index(i) * 64,
              (ordered_ids.index(i) + 1) * 64)
    for i in val_ids
])

X_train = torch.from_numpy(X[train_indices])
Y_train = torch.from_numpy(Y[train_indices])

X_val = torch.from_numpy(X[val_indices])
Y_val = torch.from_numpy(Y[val_indices])

BATCH_SIZE = 32

train_loader = DataLoader(
    TensorDataset(X_train, Y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    TensorDataset(X_val, Y_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

print("========== TRAINING DATA READY ==========")
print("Training slices:", len(train_ids))
print("Validation slices:", len(val_ids))
print("Training patches:", len(X_train))
print("Validation patches:", len(X_val))
print("Batch size:", BATCH_SIZE)
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

# Notebook cell 1685 (zero-based)
import os
import sys
import json
import time
import torch
import torch.nn as nn
import pandas as pd

from torch.amp import autocast, GradScaler

PROJECT = "work"

sys.path.insert(0, "resunet")

from MREDNet_ResUNet import MREDNet_ResUNet

# Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

device = torch.device("cuda")

# Fresh model
model = MREDNet_ResUNet(
    in_channels=1,
    base_channels=32
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001,
    weight_decay=1e-5
)

criterion = nn.L1Loss()
scaler = GradScaler("cuda")

EPOCHS = 50
PATIENCE = 10

best_val_loss = float("inf")
epochs_without_improvement = 0

checkpoint_dir = os.path.join(PROJECT, "checkpoints")
log_dir = os.path.join(PROJECT, "logs")

os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

history = []

print("========== RESUNET TRAINING STARTED ==========")
print("Model parameters:", sum(p.numel() for p in model.parameters()))
print("Training patches:", len(train_loader.dataset))
print("Validation patches:", len(val_loader.dataset))
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", EPOCHS)

training_start = time.time()

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    # Training
    model.train()
    train_loss_total = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", dtype=torch.float16):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss_total += loss.item()

    train_loss = train_loss_total / len(train_loader)

    # Validation
    model.eval()
    val_loss_total = 0.0

    with torch.no_grad():

        for inputs, targets in val_loader:

            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast("cuda", dtype=torch.float16):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            val_loss_total += loss.item()

    val_loss = val_loss_total / len(val_loader)

    epoch_time = time.time() - epoch_start

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "epoch_time_seconds": epoch_time
    }

    history.append(record)

    # Save latest recovery checkpoint
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "history": history
    }

    torch.save(
        checkpoint,
        os.path.join(checkpoint_dir, "latest_recovery.pth")
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            os.path.join(checkpoint_dir, "ResUNet_best.pth")
        )

        print("  Best checkpoint updated!")

    else:
        epochs_without_improvement += 1

    # Save history
    pd.DataFrame(history).to_csv(
        os.path.join(log_dir, "training_history.csv"),
        index=False
    )

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train L1: {train_loss:.6f} | "
        f"Val L1: {val_loss:.6f} | "
        f"Time: {epoch_time:.1f}s | "
        f"No improvement: {epochs_without_improvement}/{PATIENCE}"
    )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping activated.")
        break

total_training_time = time.time() - training_start

print("\n========== TRAINING COMPLETED ==========")
print("Best validation loss:", best_val_loss)
print("Completed epochs:", len(history))
print("Total training time:", round(total_training_time / 60, 2), "minutes")
print("Best checkpoint:", os.path.join(checkpoint_dir, "ResUNet_best.pth"))

