import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_sample_weight

# Garante que a raiz do projeto esteja no sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.preprocess import load_and_preprocess_data


def evaluate_official_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> Dict[str, float]:
    """Calcula as 4 métricas oficiais do projeto (proibido o uso isolado de Acurácia)."""
    return {
        "f1_score": round(float(f1_score(y_true, y_pred)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
    }


def train_and_track(
    csv_path: str = "data/steam_rpg_dataset.csv",
    model_type: str = "rf",
    n_estimators: int = 200,
    max_depth: int = 8,
    learning_rate: float = 0.05,
    model_output_path: str = "models/model.pkl",
    mlflow_db_uri: str = "sqlite:///mlflow.db",
) -> Tuple[object, Dict[str, float]]:
    """
    Treina o classificador com pesos balanceados, registra experimento no MLflow (SQLite)
    e exporta o modelo campeão para models/model.pkl.
    """
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data(csv_path=csv_path)

    mlflow.set_tracking_uri(mlflow_db_uri)
    mlflow.set_experiment("steam_rpg_success_prediction")

    with mlflow.start_run(run_name=f"train_{model_type}_balanced"):
        if model_type == "rf":
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                class_weight="balanced",
                random_state=42,
            )
            model.fit(X_train, y_train)
        elif model_type == "gb":
            model = GradientBoostingClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                random_state=42,
            )
            sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
            model.fit(X_train, y_train, sample_weight=sample_weights)
        elif model_type == "lr":
            model = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            )
            model.fit(X_train, y_train)
        else:
            raise ValueError(f"Modelo não suportado: {model_type}")

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_official_metrics(y_test, y_pred, y_proba)

        # Log de Hiperparâmetros no MLflow
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("n_estimators", 0 if model_type == "lr" else n_estimators)
        mlflow.log_param("max_depth", 0 if model_type == "lr" else max_depth)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_param("num_features", X_train.shape[1])
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        if model_type == "gb":
            mlflow.log_param("learning_rate", learning_rate)

        # Log das 4 Métricas Oficiais no MLflow
        mlflow.log_metrics(metrics)

        # Log do Artefato no MLflow
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Salvamento Local do Artefato Campeão (models/model.pkl)
        os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
        artifact_bundle = {
            "model": model,
            "model_type": model_type,
            "feature_columns": list(X_train.columns),
            "metrics": metrics,
        }
        joblib.dump(artifact_bundle, model_output_path)

        print(f"=== TREINAMENTO RASTREADO NO MLFLOW ({model_type.upper()}) ===")
        print(f"F1-Score (Primária): {metrics['f1_score']}")
        print(f"PR-AUC:              {metrics['pr_auc']}")
        print(f"Recall:              {metrics['recall']}")
        print(f"Precision:           {metrics['precision']}")
        print(f"Banco MLflow:        {mlflow_db_uri}")
        print(f"Artefato Campeão:    {model_output_path}")

    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treinamento Oficial com MLflow - Steam RPG")
    parser.add_argument("--input", type=str, default="data/steam_rpg_dataset.csv")
    parser.add_argument("--model-type", choices=["rf", "gb", "lr"], default="rf")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--output", type=str, default="models/model.pkl")
    args = parser.parse_args()

    train_and_track(
        csv_path=args.input,
        model_type=args.model_type,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        model_output_path=args.output,
    )