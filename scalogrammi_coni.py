import os
import sys
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm


# ======================================================
# DEVICE
# ======================================================
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print("Using device:", device)


# ======================================================
# CONFIG
# ======================================================
CSV_PATH = "dataset_malattia_scalogrammi.csv"
BASE_DIR = "scalograms"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
NUM_WORKERS = 0   # più stabile su macOS


# ======================================================
# DATASET
# ======================================================
class CONIScalogramDataset(Dataset):
    def __init__(self, df, transform=None, base_dir=BASE_DIR):
        self.df = df.reset_index(drop=True)
        self.img_cols = df.columns[:-1]
        self.labels = df.iloc[:, -1].values.astype(int)
        self.transform = transform
        self.base_dir = base_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        channels = []

        for col in self.img_cols:
            img_path = os.path.join(self.base_dir, row[col])
            img = Image.open(img_path).convert("L")

            if self.transform:
                img = self.transform(img)

            channels.append(img)

        x = torch.cat(channels, dim=0)
        y = self.labels[idx]
        return x, y


# ======================================================
# TRANSFORMS
# ======================================================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),   # OK per scalogrammi
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# ======================================================
# MAIN
# ======================================================
if __name__ == "__main__":

    # -------------------------
    # LOAD CSV
    # -------------------------
    df = pd.read_csv(CSV_PATH, sep=';')
    print(df.iloc[:, -1].value_counts())
    print("Classificazione binaria: 0 = sano, 1 = malato")

    # -------------------------
    # TEST SET MANUALE (bilanciato)
    # -------------------------
    minority_class = 1
    num_test_minority = 15
    num_test_majority = 25

    minority_df = df[df.iloc[:, -1] == minority_class]
    majority_df = df[df.iloc[:, -1] != minority_class]

    assert len(minority_df) >= num_test_minority
    assert len(majority_df) >= num_test_majority

    minority_test_df = minority_df.sample(n=num_test_minority, random_state=42)
    majority_test_df = majority_df.sample(n=num_test_majority, random_state=42)

    test_df = pd.concat([minority_test_df, majority_test_df])
    train_val_df = df.drop(test_df.index)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.3,
        stratify=train_val_df.iloc[:, -1],
        random_state=42
    )

    # -------------------------
    # DATASETS
    # -------------------------
    train_ds = CONIScalogramDataset(train_df, transform=train_transform)
    val_ds   = CONIScalogramDataset(val_df, transform=test_transform)
    test_ds  = CONIScalogramDataset(test_df, transform=test_transform)

    # -------------------------
    # OVERSAMPLING (TRAIN ONLY)
    # -------------------------
    train_labels = train_df.iloc[:, -1].values.astype(int)
    class_counts = np.bincount(train_labels)
    class_weights = 1. / class_counts
    sample_weights = class_weights[train_labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    # -------------------------
    # DATALOADERS
    # -------------------------
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    # -------------------------
    # MODELLO: RESNET18 PRETRAINED (12 CANALI)
    # -------------------------
    model = models.resnet18(weights=None)
    state_dict = torch.load("resnet18-f37072fd.pth", map_location="cpu")
    model.load_state_dict(state_dict)

    old_conv = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=12,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    # adattamento pesi pretrained
    with torch.no_grad():
        model.conv1.weight[:, :3] = old_conv.weight
        model.conv1.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True)

    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device).float()

    print("Modello pronto:")
    print(" - Input channels:", model.conv1.in_channels)
    print(" - Output classes:", model.fc.out_features)

    # -------------------------
    # OPTIM
    # -------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # ======================================================
    # TRAINING
    # ======================================================
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        all_preds, all_labels = [], []

        pbar = tqdm(total=len(train_loader), desc=f"Epoch {epoch}/{EPOCHS}", unit="batch")

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * xb.size(0)
            preds = out.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())
            pbar.update(1)

        pbar.close()

        train_loss /= len(train_loader.dataset)
        train_acc = np.mean(np.array(all_preds) == np.array(all_labels))

        print(f"Epoch {epoch}/{EPOCHS} - Train loss: {train_loss:.4f} | Acc: {train_acc:.4f}")

        # -------------------------
        # VALIDATION
        # -------------------------
        model.eval()
        val_loss = 0.0
        correct = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                loss = criterion(out, yb)

                val_loss += loss.item() * xb.size(0)
                preds = out.argmax(dim=1)
                correct += (preds == yb).sum().item()

        val_loss /= len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        print(f"Validation loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "fine_tuned_coni_resnet18.pth")
            print(f"✅ Modello salvato (Val Acc = {best_val_acc:.4f})")

    # ======================================================
    # TEST
    # ======================================================
    print("\n=== TEST SET EVALUATION ===")
    model.load_state_dict(torch.load("fine_tuned_coni_resnet18.pth"))
    model.eval()

    all_preds, all_targets = [], []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            preds = out.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(yb.cpu().numpy())

    print("\nClassification Report:")
    print(classification_report(all_targets, all_preds, target_names=["sano", "malato"]))

    print("Confusion Matrix:")
    print(confusion_matrix(all_targets, all_preds))
