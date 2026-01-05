import os
import sys
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score


# ======================================================
# LOGGER
# ======================================================
class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


sys.stdout = Logger("training_log_ptbxl_binary.txt")
sys.stderr = sys.stdout


# ======================================================
# DEVICE
# ======================================================
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# ======================================================
# CONFIG
# ======================================================
CSV_PATH = "scalogramspath_con_malattia.csv"
BASE_DIR = "scalograms_1"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-4
NUM_WORKERS = 0  # stabile su macOS


# ======================================================
# DATASET
# ======================================================
class PTBXLScalogramDataset(Dataset):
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
# MAIN
# ======================================================
def main():

    # -------------------------
    # LOAD CSV
    # -------------------------
    df = pd.read_csv(CSV_PATH, sep=';')
    print("Distribuzione classi originali:")
    print(df.iloc[:, -1].value_counts())

    # -------------------------
    # BINARIZZAZIONE ETICHETTE
    # -------------------------
    HEALTHY_LABEL = "NORM"  # <<< CAMBIA SE NECESSARIO

    df.iloc[:, -1] = df.iloc[:, -1].apply(
        lambda x: 0 if x == HEALTHY_LABEL else 1
    )

    print("\nDistribuzione classi binarie (0=sano, 1=malato):")
    print(df.iloc[:, -1].value_counts())

    # -------------------------
    # LABEL ENCODER (ora 2 classi)
    # -------------------------
    le = LabelEncoder()
    df.iloc[:, -1] = le.fit_transform(df.iloc[:, -1])
    num_classes = len(le.classes_)

    print("Classi finali:", le.classes_)
    assert num_classes == 2, "ERRORE: le classi non sono binarie!"

    # -------------------------
    # SPLIT
    # -------------------------
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df.iloc[:, -1], random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df.iloc[:, -1], random_state=42
    )

    # -------------------------
    # TRANSFORMS
    # -------------------------
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # -------------------------
    # DATASETS & LOADERS
    # -------------------------
    train_loader = DataLoader(
        PTBXLScalogramDataset(train_df, transform),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        PTBXLScalogramDataset(val_df, transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    test_loader = DataLoader(
        PTBXLScalogramDataset(test_df, transform),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    # -------------------------
    # MODEL: RESNET18 (15 CANALI)
    # -------------------------
    model = models.resnet18(weights=None)
    state_dict = torch.load("resnet18-f37072fd.pth", map_location="cpu")
    model.load_state_dict(state_dict)
    print("ResNet18 pretrained caricato")

    old_conv = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=15, out_channels=64,
        kernel_size=7, stride=2, padding=3, bias=False
    )

    with torch.no_grad():
        model.conv1.weight[:, :3] = old_conv.weight
        model.conv1.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True)

    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    # -------------------------
    # OPTIM
    # -------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    # ======================================================
    # TRAINING
    # ======================================================
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_preds, train_labels = [], []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * xb.size(0)
            preds = out.argmax(dim=1)

            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(yb.cpu().numpy())

        train_loss /= len(train_loader.dataset)
        train_acc = np.mean(np.array(train_preds) == np.array(train_labels))
        train_precision = precision_score(train_labels, train_preds, zero_division=0)
        train_recall = recall_score(train_labels, train_preds, zero_division=0)

        # -------- VALIDATION --------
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

        print(
            f"[Epoch {epoch}/{EPOCHS}] "
            f"Train loss: {train_loss:.4f} | "
            f"Acc: {train_acc:.4f} | "
            f"Prec: {train_precision:.4f} | "
            f"Recall: {train_recall:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model_binary.pth")
            print(f"✔ Modello salvato (val_acc={best_val_acc:.4f})")

    # ======================================================
    # TEST
    # ======================================================
    print("\nTEST SET EVALUATION")
    model.load_state_dict(torch.load("best_model_binary.pth"))
    model.eval()

    all_preds, all_targets = [], []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            out = model(xb)
            preds = out.argmax(dim=1).cpu().numpy()

            all_preds.append(preds)
            all_targets.append(yb.numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    print("\nClassification Report:")
    print(classification_report(all_targets, all_preds, target_names=["sano", "malato"]))

    print("Confusion Matrix:")
    print(confusion_matrix(all_targets, all_preds))


# ======================================================
if __name__ == "__main__":
    main()
