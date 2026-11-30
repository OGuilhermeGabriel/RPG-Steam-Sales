import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from api.main import app
from src.preprocess import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    compute_target_and_filter,
    extract_features,
)

client = TestClient(app)


def test_no_data_leakage_in_features():
    """Garante que colunas pós-lançamento são integralmente removidas de X."""
    raw_sample = pd.DataFrame([{
        "price_usd": 29.99,
        "num_languages_text": 10,
        "num_languages_audio": 2,
        "has_controller_support": 1,
        "has_achievements": 1,
        "min_ram_gb": 8.0,
        "developer": "Studio A",
        "publisher": "Studio A",
        "tags": "Action RPG|Open World|Singleplayer",
        # Colunas proibidas (Data Leakage)
        "positive_reviews": 50000,
        "negative_reviews": 2000,
        "total_reviews": 52000,
        "owners": "1,000,000 .. 2,000,000",
        "average_playtime": 3500,
        "ccu": 12000,
    }])

    X = extract_features(raw_sample)

    for forbidden_col in FORBIDDEN_LEAKAGE_COLUMNS:
        assert forbidden_col not in X.columns, f"Data Leakage detectado: {forbidden_col}"
    assert X.shape[1] == 29


def test_target_calculation_and_maturity_rule():
    """Valida filtro de maturação (>= 30 dias) e regra AND (VR >= 50 e Q >= 0.80)."""
    sample_df = pd.DataFrame([
        # Caso 1: Sucesso (60 dias = 2 meses, 200 pos, 20 neg -> VR=110, Q=0.909 -> Y=1)
        {
            "app_id": 1,
            "release_date": "2026-09-27",
            "collected_at": "2026-11-26",
            "positive_reviews": 200,
            "negative_reviews": 20,
        },
        # Caso 2: Hypado mas quebrado (60 dias = 2 meses, 100 pos, 100 neg -> VR=100, Q=0.50 -> Y=0)
        {
            "app_id": 2,
            "release_date": "2026-09-27",
            "collected_at": "2026-11-26",
            "positive_reviews": 100,
            "negative_reviews": 100,
        },
        # Caso 3: Jogo imaturo (< 30 dias de loja -> deve ser descartado)
        {
            "app_id": 3,
            "release_date": "2026-11-15",
            "collected_at": "2026-11-26",
            "positive_reviews": 500,
            "negative_reviews": 10,
        },
    ])

    result = compute_target_and_filter(sample_df)

    assert len(result) == 2, "Jogo com menos de 30 dias deveria ter sido filtrado."
    assert int(result.loc[result["app_id"] == 1, "target"].iloc[0]) == 1
    assert int(result.loc[result["app_id"] == 2, "target"].iloc[0]) == 0


def test_api_predict_endpoint():
    """Valida que o endpoint POST /predict retorna status 200 e probabilidade entre 0 e 1."""
    payload = {
        "name": "Cyber Quest RPG",
        "price_usd": 24.99,
        "num_languages_text": 14,
        "num_languages_audio": 2,
        "has_controller_support": 1,
        "has_achievements": 1,
        "min_ram_gb": 8.0,
        "developer": "Larian Test",
        "publisher": "Larian Test",
        "tags": ["CRPG", "Story Rich", "Turn-Based", "Choices Matter", "Singleplayer"],
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["success_probability"] <= 1.0
    assert data["predicted_class"] in [0, 1]