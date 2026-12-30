import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

DATA_PATH = Path("data/spam_20k.csv")
OUTPUT_DIR = Path("outputs")
MIN_ROWS = 20000

MAX_VOCAB = 20000
MAX_LEN = 120
EMBED_DIM = 128
HIDDEN_DIM = 256
BATCH_SIZE = 128
EPOCHS = 5
LR = 1e-3
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+|[!?$]", clean_text(text))


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Place a text dataset with >= {MIN_ROWS} rows and columns "
            "'label' (ham/spam or 0/1) and 'text' in data/spam_20k.csv."
        )

    df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    if {"v1", "v2"}.issubset(df.columns) and not {"label", "text"}.issubset(df.columns):
        df = df.rename(columns={"v1": "label", "v2": "text"})

    required = {"label", "text"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected columns: {list(df.columns)}")

    df = df[["label", "text"]].dropna(subset=["label", "text"]).copy()
    label_map = {"ham": 0, "spam": 1, "0": 0, "1": 1, 0: 0, 1: 1}
    df["label_num"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(label_map)
    )
    df = df.dropna(subset=["label_num"]).copy()
    df["label_num"] = df["label_num"].astype(int)
    df["text"] = df["text"].astype(str).map(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    if len(df) < MIN_ROWS:
        raise ValueError(
            f"Dataset has {len(df)} rows, which is below UAP PM requirement of {MIN_ROWS} rows."
        )
    return df


def build_vocab(texts: list[str], max_vocab: int = MAX_VOCAB) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in counter.most_common(max_vocab - len(vocab)):
        vocab[token] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)][:max_len]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


class SpamDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int]):
        self.x = np.array([encode_text(t, vocab) for t in texts], dtype=np.int64)
        self.y = np.array(labels, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]), torch.tensor(self.y[idx])


class BiRNNClassifier(nn.Module):
    def __init__(
        self,
        arch: str,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.arch = arch.lower()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)

        rnn_cls = nn.LSTM if self.arch == "bilstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head_drop = nn.Dropout(dropout)
        # Bidirectional output is hidden_dim * 2 (512 when hidden_dim=256)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.emb_drop(self.embedding(x))
        out, _ = self.rnn(emb)
        # Mean + max pooling over sequence length -> (batch, hidden_dim * 2)
        mean_pool = out.mean(dim=1)
        max_pool = out.max(dim=1).values
        feat = self.head_drop(0.5 * (mean_pool + max_pool))
        return self.fc(feat).squeeze(-1)


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    probs, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            targets.extend(y.numpy().tolist())

    y_true = np.array(targets, dtype=int)
    y_prob = np.array(probs, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, target_names=["ham", "spam"], output_dict=True, zero_division=0)
    return metrics, cm, report


def train_and_eval(arch: str, train_loader, val_loader, test_loader, vocab_size: int, device: torch.device):
    model = BiRNNClassifier(arch=arch, vocab_size=vocab_size).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_state = None
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        val_metrics, _, _ = evaluate_model(model, val_loader, device)
        train_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})
        print(
            f"[{arch.upper()}] Epoch {epoch}/{EPOCHS} "
            f"loss={train_loss:.4f} val_f1={val_metrics['f1']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["f1"] >= best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    test_metrics, cm, report = evaluate_model(model, test_loader, device)
    return model, test_metrics, cm, report, history


def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = load_dataset(DATA_PATH)
    texts = df["text"].tolist()
    labels = df["label_num"].tolist()

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    vocab = build_vocab(X_train)
    joblib.dump(vocab, OUTPUT_DIR / "vocab.joblib")

    train_loader = DataLoader(SpamDataset(X_train, y_train, vocab), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SpamDataset(X_val, y_val, vocab), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(SpamDataset(X_test, y_test, vocab), batch_size=BATCH_SIZE, shuffle=False)

    comparison_rows = []
    artifacts = {
        "dataset_rows": len(df),
        "max_len": MAX_LEN,
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "models": {},
    }

    for arch in ("bilstm", "bigru"):
        model, metrics, cm, report, history = train_and_eval(
            arch, train_loader, val_loader, test_loader, len(vocab), device
        )
        ckpt_path = OUTPUT_DIR / f"{arch}.pt"
        torch.save(model.state_dict(), ckpt_path)

        comparison_rows.append({"model": arch.upper(), **metrics})
        artifacts["models"][arch] = {
            "checkpoint": str(ckpt_path),
            "test_metrics": metrics,
            "confusion_matrix": cm,
            "classification_report": report,
            "history": history,
        }

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(OUTPUT_DIR / "dl_model_comparison.csv", index=False)
    (OUTPUT_DIR / "dl_artifacts.json").write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    print("\nSaved outputs to:", OUTPUT_DIR.resolve())
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()