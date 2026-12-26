import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from src.config import (
    DATA_PATH,
    FIGURES_DIR,
    LABEL_COLUMN,
    LABEL_MAP,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    TEXT_COLUMN,
)
from src.preprocess import StructuralFeatureExtractor, TextSeriesCleaner


def load_and_clean_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place your CSV there and update src/config.py if needed."
        )

    df = pd.read_csv(DATA_PATH)
    df = df[[TEXT_COLUMN, LABEL_COLUMN]].copy()
    df.columns = ["text", "label"]

    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]

    df["label"] = df["label"].map(
        lambda x: LABEL_MAP.get(x.strip().lower() if isinstance(x, str) else x)
    )
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Loaded {len(df)} unique emails (removed {before - len(df)} duplicates).")
    print(f"Class balance: {df['label'].value_counts().to_dict()} (1=spam, 0=ham)")
    return df


def build_feature_union():
    text_branch = Pipeline([
        ("clean", TextSeriesCleaner()),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=30000,
            sublinear_tf=True,
            stop_words="english",
        )),
    ])

    meta_branch = Pipeline([
        ("stats", StructuralFeatureExtractor()),
        ("scale", MaxAbsScaler()),
    ])

    return FeatureUnion([
        ("text_tfidf", text_branch),
        ("structural", meta_branch),
    ])


def get_candidate_models():
    return {
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "ComplementNB": ComplementNB(alpha=0.5),
        "LogisticRegression": LogisticRegression(
            C=2.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "CalibratedLinearSVC": CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE),
            cv=3,
        ),
    }


def save_evaluation_plots(y_true, y_pred, y_prob, model_name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    axes[1].plot(rec, prec, color="darkorange", label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


def main():
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_candidate_models()
    cv_results = {}

    print("\n--- 5-Fold Cross-Validation Benchmark (F1-Score) ---")
    best_name, best_score, best_pipeline = None, -1.0, None

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("features", build_feature_union()),
            ("clf", clf),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        mean_f1 = float(scores.mean())
        cv_results[name] = {
            "mean_f1": round(mean_f1, 4),
            "std_f1": round(float(scores.std()), 4),
        }
        print(f"{name:22s}: F1 = {mean_f1:.4f} (+/- {scores.std():.4f})")

        if mean_f1 > best_score:
            best_name, best_score, best_pipeline = name, mean_f1, pipe

    print(f"\nSelected best model: {best_name} (CV F1 = {best_score:.4f})")
    best_pipeline.fit(X_train, y_train)

    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    threshold = 0.5
    y_pred = (y_prob >= threshold).astype(int)

    print("\n--- Held-Out Test Set Report ---")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"], digits=4))

    metrics = {
        "best_model": best_name,
        "threshold": threshold,
        "cv_comparison": cv_results,
        "test_metrics": {
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        },
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    save_evaluation_plots(y_test, y_pred, y_prob, best_name)

    print(f"Saved model   -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
    print(f"Saved plots   -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()