import os
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Adiciona a raiz do projeto ao sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.preprocess import extract_features

MODEL_PATH = os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "model.pkl"))

app = FastAPI(
    title="Steam RPG Success Predictor API",
    description="API MLOps para predição de sucesso comercial e de crítica de jogos RPG na Steam.",
    version="1.0.0",
)


class RPGPreLaunchInput(BaseModel):
    name: str = Field(default="Novo Projeto RPG", description="Nome do jogo RPG")
    price_usd: float = Field(default=24.99, ge=0.0, description="Preço inicial em dólares (USD)")
    num_languages_text: int = Field(default=12, ge=1, description="Quantidade de idiomas (texto)")
    num_languages_audio: int = Field(default=2, ge=0, description="Quantidade de idiomas (dublagem)")
    has_controller_support: int = Field(default=1, ge=0, le=1, description="Suporte a controle (0 ou 1)")
    has_achievements: int = Field(default=1, ge=0, le=1, description="Conquistas Steam (0 ou 1)")
    min_ram_gb: float = Field(default=8.0, gt=0.0, description="Memória RAM mínima exigida (GB)")
    developer: str = Field(default="Indie Studio", description="Nome da desenvolvedora")
    publisher: str = Field(default="Indie Studio", description="Nome da distribuidora")
    tags: List[str] = Field(
        default=["Action RPG", "Story Rich", "Singleplayer", "Indie"],
        description="Lista de tags de subgênero do RPG",
    )


def load_model_bundle() -> Dict:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Artefato {MODEL_PATH} não encontrado. Execute 'python3 src/train.py' primeiro."
        )
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health_check():
    """Retorna o status da API e as métricas oficiais do modelo campeão carregado."""
    try:
        bundle = load_model_bundle()
        return {
            "status": "ok",
            "model_type": bundle.get("model_type", "unknown"),
            "num_features": len(bundle.get("feature_columns", [])),
            "metrics": bundle.get("metrics", {}),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict")
def predict_rpg_success(payload: RPGPreLaunchInput):
    """Recebe os atributos pré-lançamento de um RPG e retorna a probabilidade de sucesso (Y=1)."""
    try:
        bundle = load_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    # Monta um DataFrame de 1 linha e aplica a mesma função do preprocess.py
    input_df = pd.DataFrame([{
        "price_usd": payload.price_usd,
        "num_languages_text": payload.num_languages_text,
        "num_languages_audio": payload.num_languages_audio,
        "has_controller_support": payload.has_controller_support,
        "has_achievements": payload.has_achievements,
        "min_ram_gb": payload.min_ram_gb,
        "developer": payload.developer,
        "publisher": payload.publisher,
        "tags": "|".join(payload.tags),
    }])

    X_input = extract_features(input_df)
    X_input = X_input.reindex(columns=feature_columns, fill_value=0)

    prob_success = float(model.predict_proba(X_input)[0, 1])
    predicted_class = int(prob_success >= 0.50)

    return {
        "game_name": payload.name,
        "predicted_class": predicted_class,
        "success_probability": round(prob_success, 4),
        "verdict": "SUCESSO (Y = 1)" if predicted_class == 1 else "FRACASSO / ALTO RISCO (Y = 0)",
        "model_type": bundle.get("model_type", "unknown"),
    }