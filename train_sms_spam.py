from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DATA_PATH = Path("data/spam.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Download spam.csv from Kaggle and place it in data/."
        )
    df = pd.read_csv(path, encoding="latin-1")
    # Handle standard Kaggle SMS Spam Collection columns
    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    elif {"label", "text"}.issubset(df.columns):
        df = df[["label", "text"]]
    else:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")

    df = df.dropna(subset=["label", "text"]).copy()
    df["label_num"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label_num"]).copy()
    df["label_num"] = df["label_num"].astype(int)
    return df


def main() -> None:
    df = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"],
    )

    models = {
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "LinearSVC": LinearSVC(class_weight="balanced"),
    }

    rows = []
    fitted = {}

    for name, clf in models.items():
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        stop_words="english",
                        ngram_range=(1, 2),
                        max_features=10000,
                    ),
                ),
                ("clf", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        fitted[name] = pipe

        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, preds),
                "precision_spam": precision_score(y_test, preds, pos_label=1),
                "recall_spam": recall_score(y_test, preds, pos_label=1),
                "f1_spam": f1_score(y_test, preds, pos_label=1),
            }
        )
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, target_names=["ham", "spam"]))

    results = pd.DataFrame(rows).sort_values("f1_spam", ascending=False)
    results.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print("\n=== Summary (sorted by spam F1) ===")
    print(results.to_string(index=False))

    best_name = results.iloc[0]["model"]
    best_pipe = fitted[best_name]
    joblib.dump(best_pipe, OUT_DIR / "best_spam_model.joblib")

    disp = ConfusionMatrixDisplay.from_estimator(
        best_pipe,
        X_test,
        y_test,
        display_labels=["ham", "spam"],
        cmap="Blues",
    )
    disp.ax_.set_title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix_best.png", dpi=150)
    print(f"\nSaved best model ({best_name}) and confusion matrix to {OUT_DIR}/")


if __name__ == "__main__":
    main()
