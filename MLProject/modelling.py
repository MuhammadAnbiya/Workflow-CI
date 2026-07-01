"""
modelling.py (untuk MLProject / Workflow-CI)
=============================================
Script training model yang dijalankan oleh MLflow Project.
Digunakan dalam GitHub Actions CI pipeline.

Script ini akan:
1. Memuat dataset yang sudah dipreprocessing
2. Melatih model Logistic Regression + TF-IDF
3. Log metrik dan model ke MLflow
4. Menyimpan model sebagai artefak

Cara pakai (via MLflow Project):
    mlflow run . --no-conda
    
Atau langsung:
    python modelling.py --max-features 5000 --c-value 1.0

Author: Muhammad Anbiya Fatah
"""

import argparse
import os
import json
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline
import warnings
import pickle

warnings.filterwarnings("ignore")


def main():
    # ---- Parse Arguments ----
    parser = argparse.ArgumentParser(description="Train Sentiment Analysis Model")
    parser.add_argument("--max-features", type=int, default=5000,
                        help="Jumlah fitur maksimum TF-IDF")
    parser.add_argument("--c-value", type=float, default=1.0,
                        help="Regularization parameter C untuk Logistic Regression")
    parser.add_argument("--max-iter", type=int, default=1000,
                        help="Maksimum iterasi untuk solver")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Proporsi data test")
    parser.add_argument("--train-data", type=str,
                        default="dataset_preprocessing/train_data.csv",
                        help="Path ke training data")
    parser.add_argument("--test-data", type=str,
                        default="dataset_preprocessing/test_data.csv",
                        help="Path ke testing data")
    args = parser.parse_args()

    print("=" * 60)
    print("MLflow Project - Sentiment Analysis Training")
    print("=" * 60)

    # ---- Load Data ----
    print("\n[1] Loading data...")
    train_df = pd.read_csv(args.train_data)
    test_df = pd.read_csv(args.test_data)

    X_train = train_df["review_clean"].fillna("")
    y_train = train_df["sentiment"]
    X_test = test_df["review_clean"].fillna("")
    y_test = test_df["sentiment"]

    print(f"    Train: {len(X_train)} samples")
    print(f"    Test:  {len(X_test)} samples")

    # ---- Training ----
    print("\n[2] Training model...")

    with mlflow.start_run():
        # Log parameters
        mlflow.log_param("max_features", args.max_features)
        mlflow.log_param("C", args.c_value)
        mlflow.log_param("max_iter", args.max_iter)
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("vectorizer", "TfidfVectorizer")
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))

        # Build pipeline
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=args.max_features,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
            )),
            ("clf", LogisticRegression(
                C=args.c_value,
                max_iter=args.max_iter,
                random_state=42,
                solver="lbfgs",
                multi_class="multinomial",
            )),
        ])

        # Fit
        pipeline.fit(X_train, y_train)

        # Predict
        y_pred = pipeline.predict(X_test)

        # Evaluate
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted")
        recall = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision_weighted", precision)
        mlflow.log_metric("recall_weighted", recall)
        mlflow.log_metric("f1_weighted", f1)

        # Log model
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            input_example=X_train[:3].tolist(),
        )

        # Simpan classification report sebagai artefak
        report = classification_report(
            y_test, y_pred,
            target_names=["negatif", "netral", "positif"],
            output_dict=True,
        )
        os.makedirs("output", exist_ok=True)
        report_path = "output/classification_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact(report_path)

        # Simpan model sebagai pickle juga
        model_path = "output/model_pipeline.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)
        mlflow.log_artifact(model_path)

        # Log tags
        mlflow.set_tag("author", "Muhammad Anbiya Fatah")
        mlflow.set_tag("dataset", "Shopee_Reviews")
        mlflow.set_tag("ci_pipeline", "true")

        # Print results
        print(f"\n[3] Hasil Evaluasi:")
        print(f"    Accuracy:  {accuracy:.4f}")
        print(f"    Precision: {precision:.4f}")
        print(f"    Recall:    {recall:.4f}")
        print(f"    F1-Score:  {f1:.4f}")

        run = mlflow.active_run()
        print(f"\n[INFO] Run ID: {run.info.run_id}")
        print(f"[INFO] Artifact URI: {run.info.artifact_uri}")

    print("\n" + "=" * 60)
    print("TRAINING SELESAI!")
    print("=" * 60)


if __name__ == "__main__":
    main()
