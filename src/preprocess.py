import argparse
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Colunas de pós-lançamento PROIBIDAS na matriz X (para prevenção de Data Leakage)
FORBIDDEN_LEAKAGE_COLUMNS = [
    "positive_reviews",
    "negative_reviews",
    "total_reviews",
    "owners",
    "average_playtime",
    "ccu",
]

# Subgêneros e características de RPG monitorados (Multi-Hot Encoding)
RPG_SUBGENRE_TAGS = {
    "tag_action_rpg": ["Action RPG"],
    "tag_turn_based": ["Turn-Based", "Turn-Based Combat", "Turn-Based Strategy", "Turn-Based Tactics"],
    "tag_crpg": ["CRPG"],
    "tag_party_based": ["Party-Based RPG"],
    "tag_isometric": ["Isometric"],
    "tag_jrpg": ["JRPG"],
    "tag_souls_like": ["Souls-like"],
    "tag_open_world": ["Open World"],
    "tag_story_rich": ["Story Rich"],
    "tag_choices_matter": ["Choices Matter"],
    "tag_character_customization": ["Character Customization"],
    "tag_dungeon_crawler": ["Dungeon Crawler"],
    "tag_hack_and_slash": ["Hack and Slash"],
    "tag_roguelike": ["Rogue-like", "Rogue-lite", "Action Roguelike"],
    "tag_strategy_tactical": ["Strategy RPG", "Tactical RPG", "Strategy"],
    "tag_mmorpg": ["MMORPG", "Massively Multiplayer"],
    "tag_multiplayer": ["Multiplayer"],
    "tag_coop": ["Co-op", "Online Co-Op", "Co-op Campaign"],
    "tag_singleplayer": ["Singleplayer"],
    "tag_indie": ["Indie"],
    "tag_early_access": ["Early Access"],
    "tag_free_to_play": ["Free to Play", "Free To Play"],
}

BASE_PRELAUNCH_FEATURES = [
    "price_usd",
    "num_languages_text",
    "num_languages_audio",
    "has_controller_support",
    "has_achievements",
    "min_ram_gb",
    "is_self_published",
]


def compute_target_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica a Regra de Maturação (delta_t >= 1 mês) e calcula VR, Q e o alvo Y (target).
    """
    data = df.copy()

    release_dt = pd.to_datetime(data["release_date"], errors="coerce")
    collected_dt = pd.to_datetime(data["collected_at"], errors="coerce")

    # Idade do jogo na loja em meses (considerando mês comercial de 30 dias)
    days_on_store = (collected_dt - release_dt).dt.days
    data["delta_t_months"] = days_on_store / 30.0

    # Regra de Maturação: apenas jogos com pelo menos 1 mês (30 dias) após a estreia
    mature_mask = data["delta_t_months"] >= 1.0
    data = data.loc[mature_mask].copy()

    # 1. Velocidade Mensal de Avaliações: VR = (R_pos + R_neg) / max(delta_t_meses, 1)
    pos = data["positive_reviews"].astype(float)
    neg = data["negative_reviews"].astype(float)
    total_reviews = pos + neg
    denom = np.maximum(data["delta_t_months"].values, 1.0)
    data["vr_monthly"] = total_reviews / denom

    # 2. Taxa de Aprovação da Comunidade: Q = R_pos / (R_pos + R_neg)
    data["q_approval"] = np.where(total_reviews > 0, pos / total_reviews, 0.0)

    # 3. Regra de Decisão Binária (AND lógico): VR >= 50 aval/mês E Q >= 0.80
    data["target"] = (
        (data["vr_monthly"] >= 50.0) & (data["q_approval"] >= 0.80)
    ).astype(int)

    return data


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constrói a matriz X contendo EXCLUSIVAMENTE variáveis de pré-lançamento
    e garante a remoção de todas as colunas de pós-lançamento (Data Leakage).
    """
    working_df = df.drop(columns=FORBIDDEN_LEAKAGE_COLUMNS, errors="ignore").copy()

    features = pd.DataFrame(index=working_df.index)
    features["price_usd"] = working_df["price_usd"].astype(float).fillna(0.0)
    features["num_languages_text"] = working_df["num_languages_text"].astype(int).fillna(1)
    features["num_languages_audio"] = working_df["num_languages_audio"].astype(int).fillna(0)
    features["has_controller_support"] = working_df["has_controller_support"].astype(int).fillna(0)
    features["has_achievements"] = working_df["has_achievements"].astype(int).fillna(0)
    features["min_ram_gb"] = working_df["min_ram_gb"].astype(float).fillna(4.0)

    # Porte/autonomia de publicação: 1 se o próprio estúdio publica o jogo, 0 se tem publisher externa
    if "developer" in working_df.columns and "publisher" in working_df.columns:
        dev = working_df["developer"].astype(str).str.strip().str.lower()
        pub = working_df["publisher"].astype(str).str.strip().str.lower()
        features["is_self_published"] = (dev == pub).astype(int)
    elif "is_self_published" in working_df.columns:
        features["is_self_published"] = working_df["is_self_published"].astype(int)
    else:
        features["is_self_published"] = 1

    # Codificação binária (0/1) das tags de subgênero
    raw_tags = working_df.get("tags", pd.Series("", index=working_df.index)).fillna("").astype(str)
    parsed_tag_sets = raw_tags.apply(
        lambda s: {t.strip() for t in s.split("|") if t.strip()}
    )

    for col_name, target_aliases in RPG_SUBGENRE_TAGS.items():
        alias_set = set(target_aliases)
        features[col_name] = parsed_tag_sets.apply(
            lambda game_tags: int(len(game_tags.intersection(alias_set)) > 0)
        )

    # Trava de Governança: garante que nenhuma coluna proibida escapou para X
    leaked = [col for col in FORBIDDEN_LEAKAGE_COLUMNS if col in features.columns]
    if leaked:
        raise ValueError(f"VIOLAÇÃO DE GOVERNANÇA (Data Leakage) detectada em X: {leaked}")

    return features


def load_and_preprocess_data(
    csv_path: str = "data/steam_rpg_dataset.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Carrega o CSV bruto, filtra maturação, calcula Y, monta X sem leakage e divide Treino/Teste.
    """
    raw_df = pd.read_csv(csv_path)
    processed_df = compute_target_and_filter(raw_df)

    X = extract_features(processed_df)
    y = processed_df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, processed_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pré-processamento e Governança Steam RPG")
    parser.add_argument(
        "--input",
        type=str,
        default="data/steam_rpg_dataset.csv",
        help="Caminho do dataset bruto coletado via API.",
    )
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, df_proc = load_and_preprocess_data(csv_path=args.input)

    total_valid = len(df_proc)
    pos_count = int(df_proc["target"].sum())
    neg_count = total_valid - pos_count

    print("=== RESUMO DO PRÉ-PROCESSAMENTO E GOVERNANÇA ===")
    print(f"Jogos válidos (maturação >= 30 dias): {total_valid}")
    print(f"Sucessos (Y = 1): {pos_count} ({pos_count / total_valid:.1%})")
    print(f"Fracassos (Y = 0): {neg_count} ({neg_count / total_valid:.1%})")
    print(f"Total de Features Pré-Lançamento em X: {X_train.shape[1]} colunas")
    print(f"Divisão Treino / Teste: {len(X_train)} treino | {len(X_test)} teste")
    print("Verificação Anti-Leakage: APROVADA (0 colunas pós-lançamento em X)")