import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

OUTPUT_DIR = Path("outputs")
MAX_LEN = 120
EMBED_DIM = 128
HIDDEN_DIM = 256


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+|[!?$]", clean_text(text))


def encode_text(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> torch.Tensor:
    ids = [vocab.get(tok, 1) for tok in tokenize(text)][:max_len]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


class RecurrentClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        arch: str = "bilstm",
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
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.emb_drop(self.embedding(x))
        out, _ = self.rnn(emb)
        mean_pool = out.mean(dim=1)
        max_pool = out.max(dim=1).values
        feat = self.head_drop(0.5 * (mean_pool + max_pool))
        return self.fc(feat).squeeze(-1)


@st.cache_resource
def load_assets():
    artifacts_path = OUTPUT_DIR / "dl_artifacts.json"
    vocab_path = OUTPUT_DIR / "vocab.joblib"

    if not artifacts_path.exists():
        raise FileNotFoundError(f"Missing {artifacts_path}. Run `python src\\train_dl.py` first.")
    if not vocab_path.exists():
        raise FileNotFoundError(f"Missing {vocab_path}. Run `python src\\train_dl.py` first.")

    artifacts = json.loads(artifacts_path.read_text(encoding="utf-8"))
    vocab = joblib.load(vocab_path)

    meta = {
        "vocab": vocab,
        "max_len": int(artifacts.get("max_len", MAX_LEN)),
        "embed_dim": int(artifacts.get("embed_dim", EMBED_DIM)),
        "hidden_dim": int(artifacts.get("hidden_dim", HIDDEN_DIM)),
        "dataset_rows": artifacts.get("dataset_rows", 0),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}

    for arch in ("bilstm", "bigru"):
        ckpt_path = OUTPUT_DIR / f"{arch}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing {ckpt_path}. Run `python src\\train_dl.py` first.")
        model = RecurrentClassifier(
            vocab_size=len(vocab),
            arch=arch,
            embed_dim=meta["embed_dim"],
            hidden_dim=meta["hidden_dim"],
        ).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        model.eval()
        models[arch] = model

    return meta, artifacts, models, device


st.set_page_config(page_title="Deep Learning SMS Spam Detection", layout="wide")
st.title("Deep Learning SMS Spam Detection Dashboard")
st.caption("UAP PM Submission — BiLSTM vs. BiGRU (PyTorch) on 20,000+ Text Samples")

try:
    meta, artifacts, models, device = load_assets()
except Exception as exc:
    st.error(f"Failed to load artifacts: {exc}")
    st.stop()

with st.sidebar:
    st.header("Model Settings")
    arch_choice = st.selectbox("Architecture", ["bilstm", "bigru"], format_func=str.upper)
    threshold = st.slider("Spam Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
    st.markdown("---")
    st.write(f"**Device:** `{device}`")
    st.write(f"**Dataset rows:** `{meta['dataset_rows']}`")
    st.write(f"**Vocab size:** `{len(meta['vocab'])}`")

tab_predict, tab_compare = st.tabs(["Live Detector", "Model Comparison"])

with tab_predict:
    sample = st.selectbox(
        "Quick presets",
        [
            "Custom",
            "FREE entry in 2 a wkly comp to win FA Cup final tkts! Text FA to 87121 now!",
            "Hey are we still meeting for lab report review at 3pm?",
            "URGENT! Your account has been suspended. Claim refund at http://bit.ly/claim",
        ],
    )
    default_text = "" if sample == "Custom" else sample
    msg = st.text_area("SMS message", value=default_text, height=130)

    if st.button("Predict", type="primary"):
        if not msg.strip():
            st.warning("Enter an SMS message first.")
        else:
            x = encode_text(msg, meta["vocab"], max_len=meta["max_len"]).to(device)
            with torch.no_grad():
                prob = float(torch.sigmoid(models[arch_choice](x)).item())
            label = "SPAM" if prob >= threshold else "HAM"
            c1, c2 = st.columns(2)
            c1.metric("Prediction", label)
            c2.metric("Spam Probability", f"{prob:.2%}")

with tab_compare:
    comp_csv = OUTPUT_DIR / "dl_model_comparison.csv"
    if comp_csv.exists():
        st.subheader("Test Metrics")
        st.dataframe(pd.read_csv(comp_csv), use_container_width=True)

    model_info = artifacts.get("models", {}).get(arch_choice, {})
    if model_info:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(f"{arch_choice.upper()} Confusion Matrix")
            cm = np.array(model_info.get("confusion_matrix", [[0, 0], [0, 0]]))
            st.dataframe(
                pd.DataFrame(cm, index=["Actual HAM", "Actual SPAM"], columns=["Pred HAM", "Pred SPAM"]),
                use_container_width=True,
            )
        with c2:
            st.subheader(f"{arch_choice.upper()} Training History")
            hist = model_info.get("history", [])
            if hist:
                st.dataframe(pd.DataFrame(hist), use_container_width=True)