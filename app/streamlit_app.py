import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Acesso ao módulo src/ e ao modelo local
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.preprocess import extract_features

MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"

AVAILABLE_RPG_TAGS = [
    "Action RPG",
    "Turn-Based",
    "CRPG",
    "Party-Based RPG",
    "Isometric",
    "JRPG",
    "Souls-like",
    "Open World",
    "Story Rich",
    "Choices Matter",
    "Character Customization",
    "Dungeon Crawler",
    "Hack and Slash",
    "Rogue-like",
    "Strategy RPG",
    "MMORPG",
    "Multiplayer",
    "Co-op",
    "Singleplayer",
    "Indie",
    "Early Access",
    "Free to Play",
]

st.set_page_config(
    page_title="Steam RPG Success Predictor",
    page_icon="🎮",
    layout="wide",
)


@st.cache_resource
def get_model_bundle():
    """Carrega o pacote do modelo campeão diretamente do disco (models/model.pkl)."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


st.title("🎮 Predição de Sucesso de Jogos RPG na Steam")
st.markdown(
    "**Simulador Estratégico de Pré-Lançamento** — Predição de sucesso comercial e de crítica "
    "($V_R \\ge 50\\text{ avaliações/mês}$ **E** $Q \\ge 0.80$)."
)

bundle = get_model_bundle()

# Painel de Métricas Oficiais do Modelo Campeão
st.subheader("Métricas Oficiais do Modelo Campeão (MLflow)")
if bundle is not None:
    metrics = bundle.get("metrics", {})
    model_name = bundle.get("model_type", "N/A").upper()

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    col_m1.metric("Arquitetura Campeã", model_name)
    col_m2.metric("F1-Score (Primária)", f"{metrics.get('f1_score', 0):.2%}")
    col_m3.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.2%}")
    col_m4.metric("Recall", f"{metrics.get('recall', 0):.2%}")
    col_m5.metric("Precision", f"{metrics.get('precision', 0):.2%}")
else:
    st.error("⚠️ Arquivo `models/model.pkl` não encontrado. Execute `python3 src/train.py` primeiro.")

st.divider()

# Formulário de Simulação de Pré-Lançamento
st.subheader("Configurar Atributos Pré-Lançamento do Novo RPG")

col1, col2 = st.columns(2)

with col1:
    game_name = st.text_input("Nome do Projeto RPG", value="Chronicles of Eldoria")
    price_usd = st.slider("Preço de Lançamento (USD)", min_value=0.0, max_value=79.99, value=24.99, step=1.0)
    min_ram_gb = st.select_slider(
        "Requisito Mínimo de Memória RAM (GB)",
        options=[1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0],
        value=8.0,
    )
    developer = st.text_input("Estúdio Desenvolvedor (Developer)", value="Eldoria Studios")
    publisher = st.text_input("Distribuidora (Publisher)", value="Eldoria Studios")

with col2:
    num_languages_text = st.slider("Quantidade de Idiomas Suportados (Texto/Interface)", min_value=1, max_value=30, value=12)
    num_languages_audio = st.slider("Quantidade de Idiomas com Dublagem (Áudio Completo)", min_value=0, max_value=20, value=2)
    has_controller_support = st.checkbox("Suporte a Controles (Full/Partial Controller Support)", value=True)
    has_achievements = st.checkbox("Presença de Conquistas Steam (Steam Achievements)", value=True)
    selected_tags = st.multiselect(
        "Tags de Subgênero e Mecânicas (Pré-Lançamento)",
        options=AVAILABLE_RPG_TAGS,
        default=["Action RPG", "Story Rich", "Open World", "Singleplayer", "Indie"],
    )

st.divider()

if st.button("Simular Probabilidade de Sucesso na Steam", type="primary", use_container_width=True):
    if bundle is None:
        st.error("Treine o modelo primeiro com `python3 src/train.py`.")
    else:
        model = bundle["model"]
        feature_columns = bundle["feature_columns"]

        input_df = pd.DataFrame([{
            "price_usd": float(price_usd),
            "num_languages_text": int(num_languages_text),
            "num_languages_audio": int(num_languages_audio),
            "has_controller_support": int(has_controller_support),
            "has_achievements": int(has_achievements),
            "min_ram_gb": float(min_ram_gb),
            "developer": developer,
            "publisher": publisher,
            "tags": "|".join(selected_tags),
        }])

        X_input = extract_features(input_df)
        X_input = X_input.reindex(columns=feature_columns, fill_value=0)

        prob = float(model.predict_proba(X_input)[0, 1])
        pred_class = int(prob >= 0.50)
        verdict = "SUCESSO (Y = 1)" if pred_class == 1 else "FRACASSO / ALTO RISCO (Y = 0)"

        st.subheader(f"Resultado da Predição para: *{game_name}*")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric("Probabilidade Estimada de Sucesso", f"{prob:.1%}")
            st.progress(min(max(prob, 0.0), 1.0))

        with res_col2:
            if pred_class == 1:
                st.success(
                    f"### ✅ {verdict}\n"
                    "O modelo prevê **alta chance** de o jogo superar **50 avaliações/mês** "
                    "com **aprovação $\\ge 80\\%$** (*Muito Positivas*)."
                )
            else:
                st.error(
                    f"### ⚠️ {verdict}\n"
                    "O modelo aponta **risco elevado** de o título não atingir simultaneamente "
                    "a tração mínima ($V_R \\ge 50$) e a aprovação da comunidade ($Q \\ge 80\\%$)."
                )