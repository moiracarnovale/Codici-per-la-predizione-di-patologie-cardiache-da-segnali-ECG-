#!/usr/bin/env python3
"""
ClassifyECGPTB_keras.py converted to PyTorch

Questo script mantiene le funzionalità originali: conversione WFDB -> CSV (opzionale),
caricamento dei CSV PTB-XL, creazione di un Dataset PyTorch, definizione di una CNN 1D
con blocchi residual, training loop e valutazione delle metriche.

Note:
- Assicurati che la cartella `ptb-xl` sia nella stessa directory dello script o aggiorna `BASE_DIR`.
- Installa dipendenze: torch, wfdb, pandas, scikit-learn
  pip install torch wfdb pandas scikit-learn
"""

# %% 

import os
import ast
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

import wfdb

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, classification_report, roc_curve
from torch_lr_finder import LRFinder



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# %%
# -------------------------
# Config
# -------------------------
BASE_DIR = Path("ptb-xl")
RECORDS_FOLDER = "records500"
OUTPUT_ROOT = Path("ptbxl_csv")

records_dir = BASE_DIR / RECORDS_FOLDER
out_root = OUTPUT_ROOT / RECORDS_FOLDER
out_root.mkdir(parents=True, exist_ok=True)

# Classi binarie:
# 0 = NORM
# 1 = qualsiasi patologia
MAIN_CLASSES = ['NORM', 'PATH']

# Mappa SCP → classe binaria
scp_to_main = {
    'NORM': 'NORM',

    # Tutto il resto → PATH
    'STTC': 'PATH', 'ISCA': 'PATH', 'ISCI': 'PATH', 'ISC_': 'PATH', 'NST_': 'PATH',
    '_AVB': 'PATH', 'LAFB/LPFB': 'PATH', 'CLBBB': 'PATH', 'CRBBB': 'PATH', 'ILBBB': 'PATH',
    'LAO/LAE': 'PATH', 'LVH': 'PATH', 'RAO/RAE': 'PATH', 'RVH': 'PATH', 'SEHYP': 'PATH',
    'AMI': 'PATH', 'IMI': 'PATH', 'LMI': 'PATH', 'PMI': 'PATH'
}

# %%
def ptbxl_to_csv(record_id, records_dir, output_dir):
    """Convert a PTB-XL record (WFDB) to CSV with 12 leads."""
    os.makedirs(output_dir, exist_ok=True)
    record_path = os.path.join(records_dir, str(record_id))
    try:
        record = wfdb.rdrecord(record_path)
        data = record.p_signal  # shape (samples, channels)
        df = pd.DataFrame(data, columns=[f'lead_{i+1}' for i in range(data.shape[1])])
        output_file = os.path.join(output_dir, f'{record_id}.csv')
        df.to_csv(output_file, index=False)
        return output_file
    except Exception as e:
        print(f"Errore nel leggere il record {record_id}: {e}")
        return None


# %%
def load_all_ptbxl_csv(csv_folder, df_balanced, filename_col='filename_hr', verbose=False):
    """
    Carica file .npy o .csv elencati in df_balanced.
    csv_folder: Path o str che punta alla cartella radice dove sono i file (es. ptbxl_csv/records500)
    df_balanced: dataframe con colonna filename_hr e scp_codes
    Restituisce:
        X: np.ndarray (N, samples, channels)
        y: np.array (N,)
    """
    csv_root = Path(csv_folder)  # normalizza

    def map_scp_to_main(scp_code):
        try:
            if isinstance(scp_code, str) and scp_code.strip().startswith("{"):
                codes = ast.literal_eval(scp_code)
                keys = list(codes.keys())
            elif isinstance(scp_code, dict):
                keys = list(scp_code.keys())
            else:
                keys = [scp_code]
        except Exception:
            keys = [scp_code]

        for key in keys:
            for k, v in scp_to_main.items():
                if k == key or k in str(key):
                    return v
        return 'Other'

    X_list = []
    y_list = []
    missing = []

    for idx, row in df_balanced.iterrows():
        file_name = str(row[filename_col])
        scp_code = row.get('scp_codes', '')

        # normalizza il filename rimuovendo eventuali prefissi ridondanti
        p = Path(file_name)
        parts = list(p.parts)
        # rimuovi ripetizioni di RECORDS_FOLDER o csv_root.name (es. 'records500' o 'ptbxl_csv')
        while parts and (parts[0] == RECORDS_FOLDER or parts[0] == csv_root.name):
            parts.pop(0)
        file_rel = Path(*parts) if parts else Path(p.name)

        # costruisci candidati (prima .npy, poi .csv)
        candidates = []
        candidates.append(csv_root / (str(file_rel) + ".npy"))
        candidates.append(csv_root / (str(file_rel) + ".csv"))
        # prova anche basename nella radice
        candidates.append(csv_root / (file_rel.name + ".npy"))
        candidates.append(csv_root / (file_rel.name + ".csv"))
        # prova in sottocartella dir(file_rel)
        if file_rel.parent != Path('.'):
            candidates.append(csv_root / file_rel.parent / (file_rel.name + ".npy"))
            candidates.append(csv_root / file_rel.parent / (file_rel.name + ".csv"))

        found_path = None
        for cand in candidates:
            if cand.exists():
                found_path = cand
                break

        if found_path is None:
            # salva il percorso che avremmo cercato per debugging
            missing.append(str(csv_root / (str(file_rel) + ".csv")))
            if verbose and (idx + 1) % 50 == 0:
                print(f"[warn] File non trovato: {csv_root / (str(file_rel) + '.csv')} (index {idx})")
            continue

        # carica il segnale dal file trovato (.npy o .csv)
        try:
            if found_path.suffix == ".npy":
                ecg_signal = np.load(found_path)
            else:
                # csv -> pandas (attenzione all'header)
                ecg_signal = pd.read_csv(found_path, header=0).values
        except Exception as e:
            if verbose:
                print(f"[errore] Impossibile leggere {found_path}: {e}")
            missing.append(str(found_path))
            continue

        main_class = map_scp_to_main(scp_code)
        X_list.append(ecg_signal)
        y_list.append(main_class)

        if verbose and (len(X_list)) % 50 == 0:
            print(f"Caricati {len(X_list)}/{len(df_balanced)} file (trovati {len(X_list)}).")

    if len(X_list) == 0:
        # diagnostica: mostra i primi 10 filename_hr e i primi 10 missing
        sample_fnames = df_balanced[filename_col].head(10).tolist()
        raise RuntimeError(
            "Nessun file caricato. Controlla i percorsi. Esempi filename_hr dal dataframe:\n"
            f"{sample_fnames}\n"
            f"Alcuni path cercati (missing):\n{missing[:10]}"
        )

    # verifica che tutte le registrazioni abbiano la stessa forma (samples, channels)
    shapes = [s.shape for s in X_list]
    uniq_shapes = list(dict.fromkeys(shapes))  # preserve order
    if len(uniq_shapes) != 1:
        # se le lunghezze differiscono, prova a segnalare le prime differenze
        if verbose:
            print("Attenzione: registrazioni hanno forme diverse. Alcune forme trovate:", uniq_shapes[:10])
        # qui puoi decidere di padding/trim; per ora errore esplicito
        raise RuntimeError(f"Forme diverse tra segnali: {uniq_shapes}. Normalizza lunghezze o esegui padding/trim.")

    X = np.stack(X_list, axis=0)  # (N, samples, channels)
    y = np.array(y_list)
    if verbose:
        print(f"Caricati tutti i file. X shape: {X.shape}, y shape: {y.shape}")
    return X, y


# %%

class ECGDataset(Dataset):
    def __init__(self, X, y):
        # X: numpy array (N, channels, samples)
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# %%
class ConvUnit(nn.Module):
    def __init__(self, channels, kernel_size=5, pool_size=5, pool_stride=2):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_stride)

    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.relu(out + x)
        out = self.pool(out)
        return out


class CNN1D(nn.Module):
    def __init__(self, in_channels, num_blocks=5):
        super().__init__()
        self.initial = nn.Conv1d(in_channels, 32, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.blocks = nn.ModuleList([ConvUnit(32) for _ in range(num_blocks)])
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(32, 32)
        self.dropout = nn.Dropout(0.5)
        self.fc_out = nn.Linear(32, 1)  # output singolo per BCE

    def forward(self, x):
        x = self.relu(self.initial(x))
        for b in self.blocks:
            x = b(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc_out(x)  # senza sigmoid qui, usare BCEWithLogitsLoss
        return x


# %%
def train_and_evaluate(X, y, epochs=20, batch_size=32, verbose=True):
    # X: (N, samples, channels) -> convert to (N, channels, samples)
    X = np.array(X)
    if X.ndim != 3:
        raise ValueError(f"X ha dimensione {X.ndim}, ci aspettiamo (N, samples, channels)")
    X = X.transpose(0, 2, 1).astype(np.float32)

    # Trasforma le etichette in binario: 0 = NORM, 1 = non-NORM
    y_bin = np.array([0 if label == 'NORM' else 1 for label in y], dtype=np.float32)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_bin, test_size=0.30, random_state=42, stratify=y_bin
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    if verbose:
        print("TRAIN :", X_train.shape, y_train.shape)
        print("VAL   :", X_val.shape, y_val.shape)
        print("TEST  :", X_test.shape, y_test.shape)

    train_ds = ECGDataset(X_train, y_train)
    val_ds = ECGDataset(X_val, y_val)
    test_ds = ECGDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = CNN1D(in_channels=X.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    def accuracy_from_logits(logits, targets):
        preds = (torch.sigmoid(logits) > 0.5).float()
        return (preds == targets).float().mean().item()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device).float().unsqueeze(1)  # (B, 1) per BCE
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            running_acc += accuracy_from_logits(outputs, yb) * xb.size(0)

        train_loss = running_loss / len(train_ds)
        train_acc = running_acc / len(train_ds)

        # Validation
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device).float().unsqueeze(1)
                outputs = model(xb)
                loss = criterion(outputs, yb)
                val_loss += loss.item() * xb.size(0)
                val_acc += accuracy_from_logits(outputs, yb) * xb.size(0)

        val_loss = val_loss / len(val_ds)
        val_acc = val_acc / len(val_ds)

        if verbose:
            print(f"Epoch {epoch}/{epochs} — train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}")

    # Test
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            outputs = model(xb)
            preds = (torch.sigmoid(outputs) > 0.9).float().cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())

    all_preds = np.concatenate(all_preds).flatten()
    all_targets = np.concatenate(all_targets).flatten()

    precision = precision_score(all_targets, all_preds, average='binary')
    recall = recall_score(all_targets, all_preds, average='binary')
    cm = confusion_matrix(all_targets, all_preds)

    print("Precision:", precision)
    print("Recall   :", recall)
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(all_targets, all_preds))
    # --- SALVATAGGIO MODELLO E LABEL ENCODER ---
    torch.save(model.state_dict(), "model_ptbxl_bin.pth")
    #with open("le_ptbxl_bin.pkl", "wb") as f:
        #pickle.dump(le_ptbxl, f)

    return model


# %%

import pickle
from glob import glob

# ----------------- util: padd/trim segnali -----------------
def pad_trim_signals(X_list, target_samples):
    """Prende una lista di array (samples, channels) e ritorna array (N, target_samples, channels)
    -> pad con zeri o trim al centro.
    """
    out = []
    for arr in X_list:
        s, c = arr.shape
        if s == target_samples:
            out.append(arr)
        elif s < target_samples:
            # pad equally both sides
            pad_total = target_samples - s
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            pad_arr = np.pad(arr, ((pad_left, pad_right), (0,0)), mode='constant', constant_values=0)
            out.append(pad_arr)
        else:
            # trim al centro
            start = (s - target_samples) // 2
            trimmed = arr[start:start+target_samples, :]
            out.append(trimmed)
    return np.stack(out, axis=0)  # (N, samples, channels)


# %%

# ----------------- loader CONI -----------------
def load_coni_from_labels_csv(labels_csv_path, root_folder="ECG_signals", filename_col=0, label_col=1, has_header=False, verbose=False):
    """
    Legge un CSV con due colonne: [path_rel, label]
    - labels_csv_path: percorso del file (puoi passare "dataset_malattia_segnali" senza estensione; la funzione prova .csv)
    - root_folder: cartella base dove si trovano i csv ECG (es. "ECG_signals")
    - filename_col / label_col: indici (o nomi) delle colonne nel file labels
    - has_header: se True usa la prima riga come header (default False)
    Restituisce:
        X (N, samples, channels), y (array labels originali, 0/1)
    Note: prova diversi candidati di path (es. come dato, root/filename, root/filename + ".csv")
    """
    # trova il file labels (accetta nome senza .csv)
    labels_path = Path(labels_csv_path)
    if not labels_path.exists():
        if Path(str(labels_csv_path) + ".csv").exists():
            labels_path = Path(str(labels_csv_path) + ".csv")
        else:
            raise FileNotFoundError(f"File labels non trovato: {labels_csv_path}")

    # leggi il CSV di labels
    if has_header:
        df_labels = pd.read_csv(labels_path, sep=';')
    else:
        df_labels = pd.read_csv(labels_path, sep = ';', header=None)

    # se il CSV ha >2 colonne, prende le prime due
    if df_labels.shape[1] < 2:
        raise RuntimeError(f"File labels {labels_path} deve avere almeno 2 colonne (path, label). Trovate colonne: {df_labels.shape[1]}")

    # estrai colonne
    fname_series = df_labels.iloc[:, filename_col]
    label_series = df_labels.iloc[:, label_col]

    root = Path(root_folder)

    X_list = []
    y_list = []
    missing = []

    for idx, (fname_raw, lab) in enumerate(zip(fname_series, label_series)):
        fname = str(fname_raw).strip()
            # >>> AGGIUNGI QUESTA RIGA <<<
        fname = fname.replace("\\", "/")
        if fname == "" or pd.isna(fname):
            if verbose:
                print(f"[labels] riga {idx}: filename vuoto, skip")
            missing.append(f"<empty at {idx}>")
            continue

        cand_paths = []
        p = Path(fname)

        # 1) se è percorso assoluto o già valido
        cand_paths.append(Path(fname))
        # 2) root / fname (se fname è relativo)
        cand_paths.append(root / p)
        # 3) root / basename + .csv
        cand_paths.append(root / (p.name + ".csv"))
        # 4) root / dirname / basename + "_hr.csv" (nel caso tu abbia file con suffisso _hr)
        if p.suffix == "":
            cand_paths.append(root / p.parent / (p.name + "_hr.csv"))
        # 5) fallback: root / fname as string
        cand_paths.append(root / Path(str(fname)))

        found = None
        for cand in cand_paths:
            if cand.exists():
                found = cand
                break

        if found is None:
            if verbose:
                print(f"[labels] file non trovato per riga {idx}: cercati {cand_paths[:3]}")
            missing.append(str(cand_paths[0]))
            continue

        # carica il csv
        try:
            arr = pd.read_csv(found, header=0).values
        except Exception as e:
            if verbose:
                print(f"[labels] errore leggendo {found}: {e}")
            missing.append(str(found))
            continue

        # verifica 12 colonne (leads)
        if arr.ndim != 2:
            if verbose:
                print(f"[labels] formato non valido in {found}, skip")
            missing.append(str(found))
            continue

        # se il csv è trasposto (12 righe invece che 12 colonne) -> trasponi
        if arr.shape[1] == 12:
            X_list.append(arr)
            y_list.append(lab)
        elif arr.shape[0] == 12:
            X_list.append(arr.T)
            y_list.append(lab)
        else:
            if verbose:
                print(f"[labels] file {found} ha shape {arr.shape} (non 12 lead), skip")
            missing.append(str(found))
            continue

    if len(X_list) == 0:
        raise RuntimeError(f"Nessun file CONI caricato. Alcuni path cercati (prima 10): {missing[:10]}")

    # verifica forme e uniforma in array (N, samples, channels)
    shapes = [x.shape for x in X_list]
    uniq_shapes = list(dict.fromkeys(shapes))
    if len(uniq_shapes) != 1:
        # non tutte le registrazioni hanno stessa lunghezza --> verrà gestito esternamente con pad_trim_signals
        if verbose:
            print("[labels] Forme diverse trovate:", uniq_shapes)
        # convertiamo in lista numpy per poi pad/trim all'occorrenza
        X_arr = X_list
    else:
        X_arr = np.stack(X_list, axis=0)

    y_arr = np.array(list(y_list))
    if verbose:
        print(f"[labels] caricati {len(X_list)} file CONI. Alcune label esempi: {y_arr[:10]}")
    return X_arr, y_arr


# %%

# --------------- save/load model+encoder ---------------
def save_model_and_encoder(model, label_encoder, path_model="model.pth", path_le="le.pkl"):
    torch.save(model.state_dict(), path_model)
    with open(path_le, "wb") as f:
        pickle.dump(label_encoder, f)
    print(f"Salvato modello: {path_model}, encoder: {path_le}")

def load_model_and_encoder(model_class, model_kwargs, path_model="model.pth", path_le="le.pkl", device=device):
    model = model_class(**model_kwargs).to(device)
    model.load_state_dict(torch.load(path_model, map_location=device))
    with open(path_le, "rb") as f:
        le = pickle.load(f)
    return model, le

# --------------- freeze / fine-tune ---------------
def freeze_backbone(model, unfreeze_fc1=False):
    for name, p in model.named_parameters():
        p.requires_grad = False
    if hasattr(model, "fc_out"):
        for p in model.fc_out.parameters():
            p.requires_grad = True
    if unfreeze_fc1 and hasattr(model, "fc1"):
        for p in model.fc1.parameters():
            p.requires_grad = True


class BCEWithLogitsLossUnsqueeze(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = torch.nn.BCEWithLogitsLoss()

    def forward(self, outputs, targets):
        targets = targets.float().unsqueeze(1)
        return self.loss(outputs, targets)




# %%

def main():
    # Carica database (PTB-XL index)
    scp_file = BASE_DIR / "ptbxl_database.csv"
    if not scp_file.exists():
        raise FileNotFoundError(f"File non trovato: {scp_file}")

    df_db = pd.read_csv(scp_file)

    # Bilanciamento semplice (max_per_class)
    max_per_class = 770
    balanced_records = defaultdict(list)
    for idx, scp_str in enumerate(df_db['scp_codes']):
        try:
            codes = ast.literal_eval(scp_str)
            for code in codes.keys():
                if code in scp_to_main:
                    cls = scp_to_main[code]
                    if len(balanced_records[cls]) < max_per_class:
                        balanced_records[cls].append(idx)
                    break
        except Exception:
            continue

    selected_indices = sum(balanced_records.values(), [])
    df_balanced = df_db.loc[selected_indices].reset_index(drop=True)

    # (Opzionale) generare CSV da WFDB se non ci sono i CSV già pronti
    # Commenta il blocco se hai già i CSV in `ptbxl_csv`
    # --- MODIFICA PRINCIPALE: usa Path per csv_folder ---
    csv_folder = OUTPUT_ROOT / RECORDS_FOLDER           # Path object (non string)
    records_dir_str = os.path.join(str(BASE_DIR), RECORDS_FOLDER)

    for idx, row in df_balanced.iterrows():
        fh = row['filename_hr']
        # strip possible leading "records500/" if present
        if fh.startswith(f"{RECORDS_FOLDER}/"):
            fh = fh.replace(f"{RECORDS_FOLDER}/", "", 1)

        full_path_hea = os.path.join(records_dir_str, fh + ".hea")

        # out_subfolder costruito usando Path, quindi convertito in string per os.makedirs/ptbxl_to_csv
        dir_name = os.path.dirname(fh)

        # Se è vuoto (es. "01000") metti "."
        if dir_name.strip() == "":
             dir_name = "."

        out_subfolder = csv_folder / dir_name

        # Crea solo se non esiste
        if not out_subfolder.exists():
            out_subfolder.mkdir(parents=True, exist_ok=True)

        # Converte in stringa per la funzione ptbxl_to_csv
        out_subfolder_str = str(out_subfolder)


        if os.path.exists(full_path_hea):
           record_id = os.path.basename(fh)
           record_dir_for_read = os.path.join(records_dir_str, os.path.dirname(fh))

           out_csv = out_subfolder / f"{record_id}.csv"

           # 🔒 se il CSV esiste già, NON riscrivere
           if out_csv.exists():
              continue

    ptbxl_to_csv(record_id, record_dir_for_read, out_subfolder_str)


    

    # Carica CSV
    X, y = load_all_ptbxl_csv(csv_folder.as_posix(), df_balanced, filename_col="filename_hr", verbose=True)

    # Train & evaluate
    # ---------- 1) Allena su PTB-XL (multiclasse) ----------
    model_path = "model_ptbxl.pth"
    if os.path.exists(model_path):
        print("[INFO] Modello PTB-XL trovato, lo carico...")
        model_ptbxl = CNN1D(in_channels=X.shape[2])  # numero canali
        model_ptbxl.load_state_dict(torch.load(model_path))
        model_ptbxl.to(device)
        model_ptbxl.eval()
            # --- Stampe statistiche ---
       # --- Assumendo che il modello PTB-XL sia già caricato e in eval mode ---
        # --- Prepara i dati PTB-XL ---
        # X.shape = (N, samples, channels), y = label originali
        Xc = X.transpose(0, 2, 1).astype(np.float32)  # (N, channels, samples)
        xb_tensor = torch.from_numpy(Xc).float().to(device)

        with torch.no_grad():
            outs = model_ptbxl(xb_tensor)
            # Multi-classe -> softmax + argmax
            preds = (torch.sigmoid(outs) > 0.5).int().cpu().numpy()

        # --- Assicurati che y_true sia coerente con gli indici delle classi del modello ---
        y_true_int = np.array([0 if lbl == 'NORM' else 1 for lbl in y])
        # y_true = y originale

        # --- Metriche ---
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

        print("\n[INFO] Statistiche modello PTB-XL (inferenza su dati PTB-XL)")
        print("Accuracy          :", accuracy_score(y_true_int, preds))
        print("Precision (weighted):", precision_score(y_true_int, preds, average='weighted', zero_division=0))
        print("Recall (weighted)   :", recall_score(y_true_int, preds, average='weighted', zero_division=0))
        print("F1-score (weighted) :", f1_score(y_true_int, preds, average='weighted', zero_division=0))

        print("\nConfusion Matrix:\n", confusion_matrix(y_true_int, preds))
        print("\nClassification Report:\n", classification_report(y_true_int, preds, digits=4))


        
    else:
        print("[INFO] Avvio training PTB-XL...")
        model_ptbxl = train_and_evaluate(X, y, epochs=20, batch_size=32, verbose=True)
        torch.save(model_ptbxl.state_dict(), model_path)
        print("[INFO] Modello PTB-XL salvato su disk.")

    # %%

    # ---------- 2) Carica dataset CONI usando il tuo file di labels (dataset_malattia_segnali) ----------
    labels_file = "dataset_malattia_segnali"  
    coni_root = "ECG_signals"                  # cartella contenente i csv 12-lead

    # Carica i csv CONI
    X_coni_raw, y_coni_raw = load_coni_from_labels_csv(labels_file, root_folder=coni_root, has_header=False, verbose=True)
    print("Valori unici in y_coni_raw:", np.unique(y_coni_raw))
    from collections import Counter

    print("Distribuzione classi:", Counter(y_coni_raw))



    # ---------- 3) Uniforma lunghezza segnali CONI a quella usata da PTB-XL ----------
    # X (PTB) ha shape (N_ptb, samples, channels)
    target_samples = X.shape[1]
    print(f"[INFO] Target samples (PTB-XL) = {target_samples}. CONI shape originale (possibile lista): ", getattr(X_coni_raw, "shape", None))
    # se X_coni_raw è lista (forme diverse) o ha shape[1] != target_samples -> pad/trim
    if isinstance(X_coni_raw, list) or (hasattr(X_coni_raw, "shape") and X_coni_raw.shape[1] != target_samples):
        # X_coni_raw potrebbe essere lista di array (samples, channels)
        X_coni = pad_trim_signals([arr for arr in X_coni_raw], target_samples)  # ritorna (N, samples, channels)
    else:
        X_coni = X_coni_raw  # già (N, samples, channels)

    print(f"[INFO] CONI after pad/trim: {X_coni.shape}, labels: {np.unique(y_coni_raw)}")

        # ---------- 4a) Test modello PTB-XL su CONI (senza fine-tuning) ----------
    print("\n[INFO] Valutazione modello PTB-XL su dati CONI (senza fine-tuning)")
    model_ptbxl = CNN1D(in_channels=X.shape[2])  # numero canali
    model_ptbxl.load_state_dict(torch.load(model_path))
    model_ptbxl.to(device)
    model_ptbxl.eval()

 
        # --- Normalizza segnali CONI come in PTB-XL ---
    Xc = X_coni.astype(np.float32)
    eps = 1e-8
    means = Xc.mean(axis=1, keepdims=True)
    stds = Xc.std(axis=1, keepdims=True)
    Xc = (Xc - means) / (stds + eps)
    # 3) Controlla NaN/Inf e correggi
    Xc = np.nan_to_num(Xc, nan=0.0, posinf=1e6, neginf=-1e6)
    Xc = Xc.transpose(0, 2, 1)  # (N, channels, samples)
    

# --- Converti in tensor ---
    xb_tensor = torch.from_numpy(Xc).float().to(device)

    with torch.no_grad():
        outs = model_ptbxl(xb_tensor)
        preds_ptbxl = (torch.sigmoid(outs) > 0.95).int().cpu().numpy()

        # Le  etichette CONI sono già 0/1, quindi usiamole direttamente
        y_true_ptbxl = np.array(y_coni_raw, dtype=int)

        # Statistiche
        print("Accuracy          :", (preds_ptbxl == y_true_ptbxl).mean())
        print("Precision (weighted):", precision_score(y_true_ptbxl, preds_ptbxl, average='weighted', zero_division=0))
        print("Recall (weighted)   :", recall_score(y_true_ptbxl, preds_ptbxl, average='weighted', zero_division=0))
        print("F1-score (weighted) :", f1_score(y_true_ptbxl, preds_ptbxl, average='weighted', zero_division=0))
        print("\nConfusion Matrix:\n", confusion_matrix(y_true_ptbxl, preds_ptbxl))
        print("\nClassification Report:\n", classification_report(y_true_ptbxl, preds_ptbxl, digits=4))

        # Diagnostica: probabilità predette per ciascuna classe
        #probs = torch.sigmoid(outs).cpu().numpy().flatten()
        #rare_idx = np.where(y_true_ptbxl == 1)[0]  # indici della classe rara
        #print("Probabilità predette per la classe rara (1):", probs[rare_idx])
        # Indici della classe comune (0)
        #common_idx = np.where(y_true_ptbxl == 0)[0]
        #print("Prime 20 probabilità predette per la classe comune (0):", probs[common_idx[:20]])





# %%

if __name__ == "__main__":
    main()


# %%
