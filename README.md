# Deep Learning SMS Spam Detection (BiLSTM vs. BiGRU)

UAP PM Final Exam submission for the **Informatics Laboratory, University of Muhammadiyah Malang (UMM)** (Version 2.0, January 2026). The project trains two bidirectional recurrent neural networks in PyTorch and serves live predictions and evaluation metrics via Streamlit.

## Project Description

- **Objective:** Classify SMS messages as `HAM` (legitimate) or `SPAM` using deep learning and deploy an interactive web application.
- **Dataset:** `data/spam_20k.csv` (20,000 rows; `label` and `text` columns), augmented from the SMS Spam Collection (5,572 original messages; 17,319 `ham` and 2,681 `spam` in the working 20k set).
- **Important Data Caveat:** Because the 20,000-row dataset relies on augmentation from the base corpus, stratified train/validation/test splits can contain near-duplicates across splits. Document this during your assistant Q&A.
- **Source Attribution:** SMS Spam Collection (UCI / Kaggle family); note your exact download/augmentation lineage in the lab spreadsheet.

## Installation Steps

1. Clone the repository and enter the project directory:
   ```cmd
   git clone https://github.com/scratchx3/SMS-Spam-Detection-Using-TF-IDF-and-Classification-Models.git
   cd SMS-Spam-Detection-Using-TF-IDF-and-Classification-Models
   ```
2. Install dependencies (Python 3.10+ recommended):
   ```cmd
   pip install -r requirements_dl.txt
   ```
   *(If you do not have `requirements_dl.txt`, install `torch`, `streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`.)*
3. Train both models (optional if `outputs/` artifacts are already committed):
   ```cmd
   python src\train_dl.py
   ```
4. Launch the Streamlit dashboard:
   ```cmd
   streamlit run app_dl.py
   ```

## Model Description

Both models share a `BiRNNClassifier` / `RecurrentClassifier` architecture:

- **Tokenization & Encoding:** Lowercase regex tokenization (`[a-z0-9']+|[!?$]`), vocabulary capped at `MAX_VOCAB = 20000` (observed vocab size: `8748`), padded/truncated to `MAX_LEN = 120`.
- **Embedding & Recurrent Layer:** `nn.Embedding(vocab_size, 128, padding_idx=0)` with dropout (`0.3`), followed by a 1-layer bidirectional `LSTM` or `GRU` (`hidden_dim = 256`, yielding `512` concatenated features).
- **Pooling & Head:** Average of mean pooling and max pooling over the sequence dimension, dropout (`0.3`), and `nn.Linear(512, 1)` with `BCEWithLogitsLoss` (`AdamW`, `lr = 1e-3`, `batch_size = 128`, `5` epochs, gradient clipping `1.0`).

## Results and Analysis

Evaluated on the held-out test split at classification threshold `0.50`:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **BiLSTM** | 0.9947 | 1.0000 | 0.9602 | 0.9797 |
| **BiGRU** | 0.9947 | 1.0000 | 0.9602 | 0.9797 |

- **BiGRU Confusion Matrix (test split):** Actual HAM: `2598` pred HAM / `0` pred SPAM; Actual SPAM: `16` pred HAM / `386` pred SPAM.
- **Analysis:** Both architectures converged to identical test metrics at threshold `0.50` (high precision, slightly lower recall on spam), though BiGRU reached higher validation F1 by Epoch 5 (`0.9874` vs. `0.9810`). Full epoch histories and artifacts are stored in `outputs/dl_artifacts.json` and `outputs/dl_model_comparison.csv`.

## Live Demo Link

- **Streamlit Demo:** `https://sms-spam-detection-using-tf-idf-and-classification-models-mypj.streamlit.app/` 
- **Local Demo:** `http://localhost:8501` via `streamlit run app_dl.py`
