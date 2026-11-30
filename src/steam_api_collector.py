import argparse
import os
import re
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
import requests

STEAMSPY_URL = "https://steamspy.com/api.php"
STEAM_STORE_URL = "https://store.steampowered.com/api/appdetails"
RATE_LIMIT_SECONDS = 1.5  # Respeita o limite de 200 req / 5 min da Steam


def fetch_rpg_catalog_from_steamspy() -> Dict[str, dict]:
    """Busca a lista de jogos RPG e métricas brutas de reviews no SteamSpy."""
    print("[SteamSpy] Buscando catálogo de jogos RPG...")
    resp = requests.get(
        STEAMSPY_URL,
        params={"request": "genre", "genre": "RPG"},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    print(f"[SteamSpy] {len(data)} jogos RPG encontrados.")
    return data


def fetch_steamspy_tags(app_id: int) -> List[str]:
    """Busca as tags de subgênero do jogo no SteamSpy."""
    try:
        resp = requests.get(
            STEAMSPY_URL,
            params={"request": "appdetails", "appid": app_id},
            timeout=15,
        )
        if resp.status_code == 200:
            tags_data = resp.json().get("tags", {})
            if isinstance(tags_data, dict):
                return list(tags_data.keys())
    except requests.RequestException:
        pass
    return []


def parse_languages(supported_languages_html: str) -> tuple[int, int]:
    """Retorna (qtd_idiomas_texto, qtd_idiomas_dublados)."""
    if not supported_languages_html:
        return 1, 0
    main_block = supported_languages_html.split("<br>")[0]
    audio_count = main_block.count("<strong>*</strong>")
    clean_text = re.sub(r"<[^>]+>", "", main_block).replace("*", "")
    languages = [lang.strip() for lang in clean_text.split(",") if lang.strip()]
    return max(len(languages), 1), audio_count


def parse_min_ram_gb(pc_requirements: dict) -> float:
    """Extrai o requisito mínimo de memória RAM em GB."""
    if not isinstance(pc_requirements, dict):
        return 4.0
    min_html = pc_requirements.get("minimum", "") or ""
    match_gb = re.search(r"(\d+(?:\.\d+)?)\s*GB\s*RAM", min_html, flags=re.IGNORECASE)
    if match_gb:
        return float(match_gb.group(1))
    match_mb = re.search(r"(\d+)\s*MB\s*RAM", min_html, flags=re.IGNORECASE)
    if match_mb:
        return round(float(match_mb.group(1)) / 1024.0, 2)
    return 4.0


def fetch_store_details(app_id: int) -> Optional[dict]:
    """Busca metadados pré-lançamento na API oficial da Steam Store."""
    for attempt in range(3):
        try:
            resp = requests.get(
                STEAM_STORE_URL,
                params={"appids": app_id, "cc": "us", "l": "en"},
                timeout=20,
            )
            if resp.status_code == 429:
                wait_time = 30 * (attempt + 1)
                print(f"[Rate Limit 429] Aguardando {wait_time}s...")
                time.sleep(wait_time)
                continue
            resp.raise_for_status()
            app_entry = resp.json().get(str(app_id), {})
            return app_entry.get("data") if app_entry.get("success") else None
        except requests.RequestException as exc:
            print(f"[Aviso] Erro no app_id={app_id}: {exc}")
            time.sleep(2)
    return None


def enrich_game_record(app_id_str: str, spy_summary: dict) -> Optional[dict]:
    """Une dados do SteamSpy e da Steam Store em uma linha do dataset."""
    app_id = int(app_id_str)
    store_data = fetch_store_details(app_id)
    time.sleep(RATE_LIMIT_SECONDS)

    if not store_data or store_data.get("type") != "game":
        return None

    release_info = store_data.get("release_date", {})
    if release_info.get("coming_soon", False):
        return None

    parsed_date = pd.to_datetime(release_info.get("date", ""), errors="coerce")
    if pd.isna(parsed_date):
        return None

    if store_data.get("is_free", False):
        price_usd = 0.0
    elif "price_overview" in store_data:
        price_usd = round(store_data["price_overview"].get("initial", 0) / 100.0, 2)
    else:
        spy_price = float(spy_summary.get("initialprice") or spy_summary.get("price") or 0)
        price_usd = round(spy_price / 100.0, 2)

    num_lang_text, num_lang_audio = parse_languages(
        store_data.get("supported_languages", "")
    )

    categories = store_data.get("categories", []) or []
    cat_ids = {c.get("id") for c in categories if isinstance(c, dict)}
    has_controller_support = int(18 in cat_ids or 28 in cat_ids)
    has_achievements = int(
        22 in cat_ids or store_data.get("achievements", {}).get("total", 0) > 0
    )

    min_ram_gb = parse_min_ram_gb(store_data.get("pc_requirements", {}))
    developers = store_data.get("developers") or [spy_summary.get("developer", "Unknown")]
    publishers = store_data.get("publishers") or [spy_summary.get("publisher", "Unknown")]

    spy_tags = fetch_steamspy_tags(app_id)
    store_genres = [
        g.get("description", "")
        for g in (store_data.get("genres") or [])
        if isinstance(g, dict)
    ]
    all_tags = sorted(set(filter(None, spy_tags + store_genres)))

    pos_reviews = int(spy_summary.get("positive", 0) or 0)
    neg_reviews = int(spy_summary.get("negative", 0) or 0)

    return {
        "app_id": app_id,
        "name": store_data.get("name", spy_summary.get("name", "Unknown")),
        "release_date": parsed_date.strftime("%Y-%m-%d"),
        "release_year": int(parsed_date.year),
        "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        # Features Pré-Lançamento (entradas de X)
        "price_usd": price_usd,
        "num_languages_text": num_lang_text,
        "num_languages_audio": num_lang_audio,
        "has_controller_support": has_controller_support,
        "has_achievements": has_achievements,
        "min_ram_gb": min_ram_gb,
        "developer": developers[0] if developers else "Unknown",
        "publisher": publishers[0] if publishers else "Unknown",
        "tags": "|".join(all_tags),
        # Colunas Pós-Lançamento (usadas apenas para calcular Y; removidas de X)
        "positive_reviews": pos_reviews,
        "negative_reviews": neg_reviews,
        "total_reviews": pos_reviews + neg_reviews,
        "owners": str(spy_summary.get("owners", "0 .. 0")),
        "average_playtime": int(spy_summary.get("average_forever", 0) or 0),
        "ccu": int(spy_summary.get("ccu", 0) or 0),
    }


def collect_dataset(output_path: str, max_games: int = 300) -> pd.DataFrame:
    """Coleta os jogos RPG e salva o dataset local."""
    catalog = fetch_rpg_catalog_from_steamspy()

    # Amostragem balanceada ao longo do catálogo para ter jogos famosos e jogos menores (Y=1 e Y=0)
    all_items = list(catalog.items())
    if 0 < max_games < len(all_items):
        step = max(len(all_items) // max_games, 1)
        selected_items = all_items[::step][:max_games]
    else:
        selected_items = all_items

    records = []
    total = len(selected_items)
    for idx, (app_id_str, spy_summary) in enumerate(selected_items, start=1):
        print(f"[{idx}/{total}] Coletando app_id={app_id_str} ({spy_summary.get('name')})...")
        record = enrich_game_record(app_id_str, spy_summary)
        if record:
            records.append(record)

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n[Sucesso] Dataset salvo em '{output_path}' com {len(df)} jogos!")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coletor Simplificado Steam RPG")
    parser.add_argument(
        "--output",
        type=str,
        default="data/steam_rpg_dataset.csv",
        help="Caminho onde o CSV será salvo.",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=300,
        help="Quantidade de jogos para coletar.",
    )
    args = parser.parse_args()
    collect_dataset(output_path=args.output, max_games=args.max_games)