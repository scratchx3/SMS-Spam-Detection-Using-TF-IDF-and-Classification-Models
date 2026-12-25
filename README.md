# SMS Spam Detection Using TF-IDF and Classification Models

Final project for **Pembelajaran Mesin (KELAS A 2025)**.

## Dataset
- **Name:** SMS Spam Collection Dataset
- **Data Type:** Text
- **Source:** https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- **Expected File:** `data/spam.csv` (columns `v1` for label `ham`/`spam` and `v2` for message text)

## Models Compared
- Multinomial Naive Bayes (TF-IDF)
- Logistic Regression (TF-IDF)
- Linear SVM / LinearSVC (TF-IDF)

## Setup & Run
```bash
pip install -r requirements.txt
python train_sms_spam.py
