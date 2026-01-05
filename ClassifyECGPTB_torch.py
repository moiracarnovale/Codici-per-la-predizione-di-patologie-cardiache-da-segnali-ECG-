
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.utils import class_weight
import wfdb
from collections import Counter
import ast
from pathlib import Path
from collections import defaultdict
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import time

# Defaults utili per esecuzione locale (personalizzabili)
batch_size = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")




BASE_DIR = Path("ptb-xl")          # diventa ./ptb-xl
RECORDS_FOLDER = "records500"      # solo cartella 500

# Cartella output CSV (relativa)
OUTPUT_ROOT = Path("ptbxl_csv")    # diventa ./ptbxl_csv

records_dir = BASE_DIR / RECORDS_FOLDER
out_dir = OUTPUT_ROOT / RECORDS_FOLDER
out_dir.mkdir(parents=True, exist_ok=True)

print("Cartella records:", records_dir)
print("Cartella output CSV:", out_dir)



# 🔹 Contare le 5 classi principali usando diagnostic_class

# Percorso al file scp_statements.csv
scp_file = Path(BASE_DIR) / "scp_statements.csv"

# Carica il file
df_db = pd.read_csv(scp_file)

# Controllo colonne
print("Colonne disponibili:", df_db.columns.tolist())
df_db.head()

# Colonne principali da usare
MAIN_CLASSES = ['NORM', 'STTC', 'CD', 'HYP', 'MI']

# Conta i record per ciascuna classe principale
counter = df_db['diagnostic_class'].value_counts()

print("Conteggio classi principali:")
for c in MAIN_CLASSES:
    print(f"{c}: {counter.get(c, 0)}")

# Se vuoi anche vedere le sottoclassi per ogni classe principale:
subclass_counts = df_db.groupby('diagnostic_class')['diagnostic_subclass'].value_counts()

print("\nEsempio sottoclassi per le classi principali:")
for c in MAIN_CLASSES:
    print(f"\nClasse {c}:")
    if c in subclass_counts:
        print(subclass_counts[c].head(5))  # mostriamo le prime 5 sottoclassi
    else:
        print("Nessuna sottoclasse")



# Lista delle 5 classi principali
MAIN_CLASSES = ['NORM', 'STTC', 'CD', 'HYP', 'MI']

# Dizionario di mappatura dai codici SCP ai nomi classi principali
# Al momento consideriamo solo 'NORM' -> 'N', puoi aggiungere altri codici se vuoi
scp_to_main = {
    # NORM
    'NORM': 'NORM',
    
    # STTC
    'STTC': 'STTC',
    'ISCA': 'STTC',
    'ISCI': 'STTC',
    'ISC_': 'STTC',
    'NST_': 'STTC',
    
    # CD
    '_AVB': 'CD',
    'LAFB/LPFB': 'CD',
    'CLBBB': 'CD',
    'CRBBB': 'CD',
    'ILBBB': 'CD',
    
    # HYP
    'LAO/LAE': 'HYP',
    'LVH': 'HYP',
    'RAO/RAE': 'HYP',
    'RVH': 'HYP',
    'SEHYP': 'HYP',
    
    # MI
    'AMI': 'MI',
    'IMI': 'MI',
    'LMI': 'MI',
    'PMI': 'MI'
}

scp_file = Path(BASE_DIR) / "ptbxl_database.csv"

# Carica il file
df_db = pd.read_csv(scp_file)


counter = Counter()

for scp_str in df_db['scp_codes']:
    codes = ast.literal_eval(scp_str)  # converte la stringa in dizionario
    # Controlliamo se qualche codice appartiene alla mappatura
    for code in codes.keys():
        if code in scp_to_main:
            counter[scp_to_main[code]] += 1

# Stampa il conteggio
print("Conteggio record per ciascuna classe principale:")
for c in MAIN_CLASSES:
    print(f"{c}: {counter.get(c, 0)}")




# Lista delle 5 classi principali
MAIN_CLASSES = ['NORM', 'STTC', 'CD', 'HYP', 'MI']

# Dizionario di mappatura dai codici SCP ai nomi classi principali
scp_to_main = {
    'NORM': 'NORM',
    'STTC': 'STTC', 'ISCA': 'STTC', 'ISCI': 'STTC', 'ISC_': 'STTC', 'NST_': 'STTC',
    '_AVB': 'CD', 'LAFB/LPFB': 'CD', 'CLBBB': 'CD', 'CRBBB': 'CD', 'ILBBB': 'CD',
    'LAO/LAE': 'HYP', 'LVH': 'HYP', 'RAO/RAE': 'HYP', 'RVH': 'HYP', 'SEHYP': 'HYP',
    'AMI': 'MI', 'IMI': 'MI', 'LMI': 'MI', 'PMI': 'MI'
}

# Carica il database
scp_file = Path(BASE_DIR) / "ptbxl_database.csv"
df_db = pd.read_csv(scp_file)

# 🔹 Imposta il numero di record massimo per classe
max_per_class = 770

# Dizionario per raccogliere gli indici dei record selezionati per ciascuna classe
balanced_records = defaultdict(list)

for idx, scp_str in enumerate(df_db['scp_codes']):
    try:
        codes = ast.literal_eval(scp_str)
        for code in codes.keys():
            if code in scp_to_main:
                cls = scp_to_main[code]
                # Aggiungi solo se non abbiamo già raggiunto max_per_class
                if len(balanced_records[cls]) < max_per_class:
                    balanced_records[cls].append(idx)
                break  # prendi solo la prima sottoclasse trovata
    except:
        continue

# Concatenazione finale dei record selezionati
selected_indices = sum(balanced_records.values(), [])
df_balanced = df_db.loc[selected_indices].reset_index(drop=True)

# 🔹 Conteggio finale per verifica
count_check = Counter()
for scp_str in df_balanced['scp_codes']:
    codes = ast.literal_eval(scp_str)
    for code in codes.keys():
        if code in scp_to_main:
            count_check[scp_to_main[code]] += 1
            break

print("Conteggio record per ciascuna classe dopo filtraggio:")
for cls in MAIN_CLASSES:
    print(f"{cls}: {count_check.get(cls, 0)}")


def ptbxl_to_csv(record_id, records_dir, output_dir):
    """
    Converte un record PTB-XL in CSV con 12 colonne (una per ogni canale).
    
    record_id : str o int
        Identificativo del record, ad esempio "500" o "00001".
    records_dir : str
        Cartella contenente i file .dat/.hea dei record PTB-XL.
    output_dir : str
        Cartella dove salvare i CSV generati.
    """
    # Assicuriamoci che la cartella di output esista
    os.makedirs(output_dir, exist_ok=True)
    
    record_path = os.path.join(records_dir, str(record_id))  # senza estensione
    try:
        # Legge il record usando wfdb
        record = wfdb.rdrecord(record_path)
        data = record.p_signal  # array NumPy shape (samples, 12)
        
        # Trasforma in DataFrame
        df = pd.DataFrame(data, columns=[f'lead_{i+1}' for i in range(data.shape[1])])
        
        # Salva in CSV
        output_file = os.path.join(output_dir, f'{record_id}.csv')
        df.to_csv(output_file, index=False)
        return df
    except Exception as e:
        print(f"Errore nel leggere il record {record_id}: {e}")
        return None


print(df_balanced.columns.tolist())



records_dir = "ptb-xl/records500"
out_dir = "ptbxl_csv"

for idx, row in df_balanced.iterrows():
    fh = row['filename_hr']  # es. "records500/00000/00001_hr"

    # Rimuoviamo eventuale duplicazione
    if fh.startswith("records500/"):
        fh = fh.replace("records500/", "", 1)  # rimane "00000/00001_hr"

    # Path completo dei file
    full_path_hea = os.path.join(records_dir, fh + ".hea")
    full_path_dat = os.path.join(records_dir, fh + ".dat")

    # Crea la sottocartella di output se non esiste
    out_subfolder = os.path.join(out_dir, os.path.dirname(fh))
    os.makedirs(out_subfolder, exist_ok=True)

    print(f"\nRecord {idx}: {fh}")
    print(f"  HEA: {full_path_hea}")
    print(f"  DAT: {full_path_dat}")
    print(f"  Output dir: {out_subfolder}")

    if os.path.exists(full_path_hea):
        ptbxl_to_csv(os.path.basename(fh), os.path.join(records_dir, os.path.dirname(fh)), out_subfolder)
    else:
        print(f"  !! File non trovato: {full_path_hea}")




# Rimuove "records500/" dai percorsi
df_balanced['filename_hr'] = df_balanced['filename_hr'].str.replace("records500/", "")




MAIN_CLASSES = ['NORM', 'STTC', 'CD', 'HYP', 'MI']

def load_all_ptbxl_csv(csv_folder, df_balanced, filename_col='filename_lr', verbose=False):
    """
    Carica tutti i file CSV del dataset PTB-XL e restituisce X e y (classi principali).

    Args:
        csv_folder (str): percorso della cartella contenente i CSV.
        df_balanced (pd.DataFrame): DataFrame con le colonne dei file e codici SCP.
        filename_col (str): colonna del DataFrame con i nomi dei CSV ('filename_lr' o 'filename_hr').
        verbose (bool): se True stampa informazioni sul progresso.

    Returns:
        X (np.ndarray): array dei segnali ECG, shape = (n_samples, n_canali, lunghezza).
        y (np.ndarray): array delle etichette (classi principali), shape = (n_samples,).
    """

    def map_scp_to_main(scp_code):
        for key, value in scp_to_main.items():
            if key in scp_code:
                return value
        return 'Other'

    X_list = []
    y_list = []

    for idx, row in df_balanced.iterrows():
        file_name = row[filename_col]
        scp_code = row['scp_codes']

        csv_path = os.path.join(csv_folder, file_name + ".csv")
        if not os.path.exists(csv_path):
            if verbose:
                print(f"File non trovato: {csv_path}")
            continue

        # Carica CSV
        ecg_signal = pd.read_csv(csv_path, header=0).values

        # Mappa codice SCP alla classe principale
        main_class = map_scp_to_main(scp_code)

        X_list.append(ecg_signal)
        y_list.append(main_class)

        if verbose and (idx + 1) % 50 == 0:
            print(f"Caricati {idx+1}/{len(df_balanced)} file")

    X = np.array(X_list)
    y = np.array(y_list)

    if verbose:
        print(f"Caricati tutti i file. X shape: {X.shape}, y shape: {y.shape}")

    return X, y



csv_folder = "ptbxl_csv"   # percorso relativo alla directory corrente

# Carica segnali a 500 Hz
X, y = load_all_ptbxl_csv(
    csv_folder,
    df_balanced,
    filename_col="filename_hr",  # file ad alta frequenza
    verbose=True
)

# Convert to binary labels: NORM -> 0, other classes -> 1
# This keeps the rest of the pipeline compatible (use numeric labels)
y_str = y
y = np.array([0 if lbl == 'NORM' else 1 for lbl in y_str])
print("Distribuzione classi (0=NORM, 1=OTHER):", Counter(y))




from sklearn.model_selection import train_test_split
import numpy as np

# Supponiamo che y_int sia array 1D di etichette numeriche (0,1,2,...)
# oppure y_str sia array 1D di stringhe coerenti

# Prima divisione: train (70%) + temp (30%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Seconda divisione: validation (15%) + test (15%)
y_temp_labels = y_temp  # già 1D, usabile per stratify
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp_labels
)

print("TRAIN :", X_train.shape, y_train.shape)
print("VAL   :", X_val.shape, y_val.shape)
print("TEST  :", X_test.shape, y_test.shape)




# ### Define the models
# #### Convolutional Model
# * The convolutional model is taken from: https://arxiv.org/pdf/1805.00794.pdf
# 
# Model consists of:
# * An initial 1-D convolutional layer
# * 5 repeated residual blocks (`same` padding)
# * A fully-connected layer
# * A linear layer with softmax output




from sklearn.preprocessing import LabelEncoder

# --- helper per shape X -> vogliamo (N, C, L) per PyTorch Conv1d ---
def ensure_X_shape_NCL(X):
    X = np.asarray(X)
    if X.ndim == 2:
        # (N, L) -> (N, 1, L)
        return X[:, np.newaxis, :]
    elif X.ndim == 3:
        # può essere (N, L, C) oppure (N, C, L). Proviamo a rilevare:
        N, a, b = X.shape
        # se a (lunghezza) è molto più grande di b (canali) è probabile (N,L,C)
        if a > b:
            # (N, L, C) -> (N, C, L)
            return X.transpose(0, 2, 1).astype(np.float32)
        else:
            # (N, C, L) già ok
            return X.astype(np.float32)
    else:
        raise ValueError("Formato X non supportato: shape = %s" % (X.shape,))

# --- versione ECGLDataset più robusta (accetta anche y stringhe se gli passi un encoder) ---
class ECGDataset(Dataset):
    def __init__(self, X, y, label_encoder: LabelEncoder = None):
        # X deve essere (N, C, L)
        self.X = ensure_X_shape_NCL(X).astype(np.float32)
        y_arr = np.asarray(y)
        # se y è già numerico lo lasciamo; altrimenti usiamo LabelEncoder
        if np.issubdtype(y_arr.dtype, np.number):
            self.y = y_arr.astype(np.int64)
            self._le = label_encoder
        else:
            if label_encoder is None:
                self._le = LabelEncoder()
                self.y = self._le.fit_transform(y_arr).astype(np.int64)
            else:
                self._le = label_encoder
                self.y = self._le.transform(y_arr).astype(np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]            # (C, L)
        return torch.from_numpy(x), torch.tensor(self.y[idx], dtype=torch.long)

    @property
    def label_encoder(self):
        return getattr(self, "_le", None)

# ----------------------------------------------------------
# Prima di creare i DataLoader: ispeziona i dati (utile)
# ----------------------------------------------------------
print("X_train.shape:", getattr(X_train, "shape", None))
print("y_train unique (sample):", np.unique(y_train)[:20])

# --- y è già numerico (0=NORM, 1=OTHER) ---
y_train_enc = np.asarray(y_train).astype(np.int64)
y_val_enc   = np.asarray(y_val).astype(np.int64)
y_test_enc  = np.asarray(y_test).astype(np.int64)

# assicurati che X siano in formato (N,C,L)
X_train_proc = ensure_X_shape_NCL(X_train)
X_val_proc   = ensure_X_shape_NCL(X_val)
X_test_proc  = ensure_X_shape_NCL(X_test)

# crea dataset
train_ds = ECGDataset(X_train_proc, y_train_enc, label_encoder=None)
val_ds   = ECGDataset(X_val_proc,   y_val_enc,   label_encoder=None)
test_ds  = ECGDataset(X_test_proc,  y_test_enc,  label_encoder=None)


train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

# ---------------------------
# Crea modello, loss, optimizer
# ---------------------------
input_channels = X_train.shape[2] if X_train.ndim==3 else 1  # se X shape (N,L,C)
num_classes = 2  # Binary: NORM=0, OTHER=1

# Minimal placeholder CNN1DResidual (se non presente altrove)
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dropout=0.0):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = None
        if in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        out = out + identity
        out = self.act(out)
        out = self.dropout(out)
        return out


class CNN1DResidual(nn.Module):
    def __init__(self, input_channels=12, num_classes=2, base_filters=32, dropout=0.5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, base_filters, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(base_filters),
            nn.ReLU()
        )
        self.layer1 = ResidualBlock(base_filters, base_filters, kernel_size=3, dropout=dropout)
        self.layer2 = ResidualBlock(base_filters, base_filters * 2, kernel_size=3, stride=2, dropout=dropout)
        self.layer3 = ResidualBlock(base_filters * 2, base_filters * 4, kernel_size=3, stride=2, dropout=dropout)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(base_filters * 4, num_classes))

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.global_pool(out)
        out = self.classifier(out)
        return out


model = CNN1DResidual(input_channels=input_channels, num_classes=num_classes, base_filters=32, dropout=0.5)
model = model.to(device)

# Class weights (opzionale) — usa class_weight di sklearn se hai sbilanciamento
# se hai class_weights array di lunghezza num_classes:
# class_weights = torch.tensor(class_weights_np, dtype=torch.float32).to(device)
# criterion = nn.CrossEntropyLoss(weight=class_weights)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

# ---------------------------
# Training loop
# ---------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for Xb, yb in loader:
        Xb = Xb.to(device)           # shape (batch, channels, length)
        yb = yb.to(device)
        optimizer.zero_grad()
        logits = model(Xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * Xb.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += Xb.size(0)
    return running_loss / total, correct / total

def eval_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    preds_all = []
    y_all = []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            yb = yb.to(device)
            logits = model(Xb)
            loss = criterion(logits, yb)

            running_loss += loss.item() * Xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += Xb.size(0)

            preds_all.append(preds.cpu().numpy())
            y_all.append(yb.cpu().numpy())

    preds_all = np.concatenate(preds_all)
    y_all = np.concatenate(y_all)
    return running_loss / total, correct / total, preds_all, y_all

# Run training
n_epochs = 20
best_val_acc = 0.0
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

for epoch in range(1, n_epochs+1):
    t0 = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc, _, _ = eval_model(model, val_loader, criterion, device)
    scheduler.step(val_acc)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    t1 = time.time()
    print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} acc={train_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f} | time={t1-t0:.1f}s")

    # salva miglior modello
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_model.pt")
        print(" Saved best model (val_acc improved).")

# ---------------------------
# Test / report
# ---------------------------
# carica best model (opzionale)
model.load_state_dict(torch.load("best_model.pt", map_location=device))

test_loss, test_acc, y_pred, y_true = eval_model(model, test_loader, criterion, device)
print("Test loss:", test_loss)
print("Test acc :", test_acc)

# Metriche dettagliate (binary: 0=NORM, 1=OTHER)
print(
    "\nClassification report:\n",
    classification_report(y_true, y_pred, target_names=["NORM", "OTHER"])
)
print("\nConfusion matrix:\n", confusion_matrix(y_true, y_pred))

precision = precision_score(y_true, y_pred, average='binary', pos_label=1)
recall = recall_score(y_true, y_pred, average='binary', pos_label=1)
print("Precision (pos_label=1, OTHER):", precision)
print("Recall    (pos_label=1, OTHER):", recall)



