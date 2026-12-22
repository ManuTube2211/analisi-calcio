
# analysis.py – toolkit per Football Analysis
# Versione riscritta: fix modello Dixon-Coles, groupby più robusto, fallback xG coerente
 
from __future__ import annotations
 
import io
import math
import html
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from typing import Dict, Tuple
from urllib.parse import urlencode
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import requests
 
# ============================================================
# Normalizzazione dati
# ============================================================
 
# Colonne che, se assenti, vengono create a 0 (statistiche opzionali)
OPTIONAL_NUMERIC_COLS = [
    "home_possession", "away_possession",
    "home_shots", "away_shots",
    "home_shots_on_target", "away_shots_on_target",
    "home_corners", "away_corners",
    "home_yellow", "away_yellow",
]
 
REQUIRED_COLS = ["date", "home_team", "away_team", "home_score", "away_score"]
 
RENAME_MAP = {
    "xG": "home_xg",
    "xG.1": "away_xg",
    "home_xG": "home_xg",
    "away_xG": "away_xg",
    "home_exp_goals": "home_xg",
    "away_exp_goals": "away_xg",
    "away_possesion": "away_possession",  # typo comune nei CSV
}
 
 
def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizza colonne e tipi. Gli xG sono mantenuti per il solo motore predittivo.
 
    Solleva ValueError con un messaggio chiaro se mancano colonne obbligatorie,
    così l'app puo' mostrare l'errore invece di un traceback grezzo di pandas.
    """
    df = df.copy()
 
    # 1) Pulizia nomi colonna
    df.columns = [c.strip() for c in df.columns]
    df.rename(columns=RENAME_MAP, inplace=True)
    # I cartellini rossi non fanno parte delle statistiche gestite dall'app.
    red_card_columns = [
        column for column in df.columns
        if "red" in column.casefold() or "ross" in column.casefold()
    ]
    df.drop(columns=red_card_columns, errors="ignore", inplace=True)
 
    # 2) Controllo colonne obbligatorie
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Mancano colonne obbligatorie: {missing}. "
            f"Colonne trovate nel file: {list(df.columns)}"
        )
 
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)  # CSV in formato gg/mm/aa
 
    # 2b) Nomi squadra: rimuovo spazi extra, altrimenti "Milan" e "Milan " (con uno
    # spazio in più per un errore di battitura nel CSV) verrebbero trattate come due
    # squadre diverse, con statistiche sparse su due righe invece che una sola.
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
 
    # 3) Pulizia possesso palla: "55%" -> 55.0 ; "55,3%" -> 55.3
    for col in ["home_possession", "away_possession"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("%", "", regex=False)
                .str.replace(",", ".", regex=False)
            )
 
    # 4) Conversione numerica delle colonne opzionali (create a 0 se assenti)
    for col in OPTIONAL_NUMERIC_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
 
    # 5) Gol: numerici, poi Int64 nullable
    for col in ["home_score", "away_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
 
    # 6) xG: conversione se presenti, altrimenti NaN; in assenza di dato si
    # usa il gol reale della singola partita come fallback per il motore.
    for col in ["home_xg", "away_xg"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df["home_xg"] = df["home_xg"].where(
        df["home_xg"].notna() & (df["home_xg"] != 0), df["home_score"]
    )
    df["away_xg"] = df["away_xg"].where(
        df["away_xg"].notna() & (df["away_xg"] != 0), df["away_score"]
    )

    # 7) Righe non valide fuori (gol mancanti = partita non giocata/errata)
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    df["home_score"] = df["home_score"].astype("Int64")
    df["away_score"] = df["away_score"].astype("Int64")
 
    # 8) Colonne opzionali di contesto
    for c in ["competition", "round", "season"]:
        if c not in df.columns:
            df[c] = pd.NA
 
    df = df.sort_values("date").reset_index(drop=True)
    return df
 
 
# ============================================================
# Classifica
# ============================================================
 
@dataclass
class PointSchema:
    win: int = 3
    draw: int = 1
    loss: int = 0
 
 
def compute_table(df: pd.DataFrame, schema: PointSchema = PointSchema()) -> pd.DataFrame:
    """Classifica totale con statistiche dettagliate."""
 
    col_map_home = {
        "home_team": "team", "home_score": "gf", "away_score": "ga",
        "home_possession": "poss_f", "away_possession": "poss_a",
        "home_shots": "shots_f", "away_shots": "shots_a",
        "home_shots_on_target": "st_f", "away_shots_on_target": "st_a",
        "home_corners": "corners_f", "away_corners": "corners_a",
        "home_yellow": "yellow_f",
    }
    col_map_away = {
        "away_team": "team", "away_score": "gf", "home_score": "ga",
        "away_possession": "poss_f", "home_possession": "poss_a",
        "away_shots": "shots_f", "home_shots": "shots_a",
        "away_shots_on_target": "st_f", "home_shots_on_target": "st_a",
        "away_corners": "corners_f", "home_corners": "corners_a",
        "away_yellow": "yellow_f",
    }
 
    h = df[list(col_map_home.keys())].rename(columns=col_map_home)
    a = df[list(col_map_away.keys())].rename(columns=col_map_away)
    long = pd.concat([h, a], ignore_index=True)
 
    long["W"] = (long["gf"] > long["ga"]).astype(int)
    long["D"] = (long["gf"] == long["ga"]).astype(int)
    long["L"] = (long["gf"] < long["ga"]).astype(int)
 
    g = long.groupby("team", as_index=False).agg(
        GP=("gf", "count"),
        W=("W", "sum"), D=("D", "sum"), L=("L", "sum"),
        GF=("gf", "sum"), GA=("ga", "sum"),
        ShotsF=("shots_f", "sum"), ShotsA=("shots_a", "sum"),
        StF=("st_f", "sum"), StA=("st_a", "sum"),
        CornersF=("corners_f", "sum"), CornersA=("corners_a", "sum"),
        Yellow=("yellow_f", "sum"),
        PossAvg=("poss_f", "mean"),
    )
 
    g["GD"] = g["GF"] - g["GA"]
    g["Pts"] = g["W"] * schema.win + g["D"] * schema.draw + g["L"] * schema.loss
    gp_safe = g["GP"].replace(0, 1)
    g["PPG"] = g["Pts"] / gp_safe
    g["WinRate"] = (g["W"] / gp_safe) * 100.0
 
    for src, dst in [
        ("ShotsF", "ShotsF_pG"), ("ShotsA", "ShotsA_pG"),
        ("StF", "StF_pG"), ("StA", "StA_pG"),
        ("CornersF", "CornersF_pG"), ("CornersA", "CornersA_pG"),
    ]:
        g[dst] = g[src] / gp_safe
 
    g = g.sort_values(["Pts", "GD", "GF"], ascending=[False, False, False]).reset_index(drop=True)
    g.insert(0, "Pos", range(1, len(g) + 1))
    return g
 
 
# ============================================================
# Modello Gol (Poisson + Dixon-Coles)
# ============================================================
 
def _league_baselines(df: pd.DataFrame) -> Dict[str, float]:
    """Media gol e xG per squadra in campionato, per il solo motore interno."""
    gpt = float((df["home_score"] + df["away_score"]).mean() / 2.0)
    xgpt = float((df["home_xg"] + df["away_xg"]).mean() / 2.0)
    return {"gpt": gpt, "xgpt": xgpt}
 
 
def _weighted_group_stats(df_w: pd.DataFrame, team_col: str, cols: Dict[str, str]) -> pd.DataFrame:
    """Somma pesata di più colonne per squadra, senza usare .apply(pd.Series).
 
    cols: mappa {nome_colonna_output: nome_colonna_input}. Ogni colonna di
    input viene moltiplicata per il peso e sommata; evita il pattern
    groupby().apply(lambda g: pd.Series({...})) che è più lento e soggetto
    a deprecazioni nelle versioni recenti di pandas.
    """
    tmp = pd.DataFrame({team_col: df_w[team_col]})
    for out_name, in_name in cols.items():
        tmp[out_name] = df_w[in_name] * df_w["weight"]
    tmp["weight_sum"] = df_w["weight"]
    return tmp.groupby(team_col, as_index=False).sum(numeric_only=True)
 
 
def _team_strengths(df: pd.DataFrame, half_life_days: int = 60) -> pd.DataFrame:
    """Parametri di forza delle squadre (attacco/difesa, casa/trasferta)."""
    base = _league_baselines(df)
    gpt = base.get("gpt") or 1.3
    xgpt = base.get("xgpt") or 1.3
 
    df_w = df.copy()
    latest = df_w["date"].max()
    days_past = (latest - df_w["date"]).dt.days
    if half_life_days > 0:
        alpha = np.log(2) / half_life_days
        df_w["weight"] = np.exp(-alpha * days_past)
    else:
        df_w["weight"] = 1.0
 
    home_stats = _weighted_group_stats(
        df_w, "home_team",
        {"GF_H": "home_score", "GA_H": "away_score", "XGF_H": "home_xg", "XGA_H": "away_xg"},
    ).rename(columns={"home_team": "team", "weight_sum": "weight_H"})
 
    away_stats = _weighted_group_stats(
        df_w, "away_team",
        {"GF_A": "away_score", "GA_A": "home_score", "XGF_A": "away_xg", "XGA_A": "home_xg"},
    ).rename(columns={"away_team": "team", "weight_sum": "weight_A"})
 
    stats = pd.merge(home_stats, away_stats, on="team", how="outer").fillna(0)
 
    stats["weight_H"] = stats["weight_H"].replace(0, 1)
    stats["weight_A"] = stats["weight_A"].replace(0, 1)
 
    stats["att_home_G"] = (stats["GF_H"] / stats["weight_H"]) / gpt
    stats["def_home_G"] = (stats["GA_H"] / stats["weight_H"]) / gpt
    stats["att_away_G"] = (stats["GF_A"] / stats["weight_A"]) / gpt
    stats["def_away_G"] = (stats["GA_A"] / stats["weight_A"]) / gpt
    stats["att_home_XG"] = (stats["XGF_H"] / stats["weight_H"]) / xgpt
    stats["def_home_XG"] = (stats["XGA_H"] / stats["weight_H"]) / xgpt
    stats["att_away_XG"] = (stats["XGF_A"] / stats["weight_A"]) / xgpt
    stats["def_away_XG"] = (stats["XGA_A"] / stats["weight_A"]) / xgpt
 
    # Quante partite (pesate) ha giocato ogni squadra in totale: usato per
    # scalare lo shrinkage verso la media di lega su campioni piccoli.
    stats["sample_weight"] = stats["weight_H"] + stats["weight_A"]
 
    cols = [
        "team", "att_home_G", "def_home_G", "att_away_G", "def_away_G",
        "att_home_XG", "def_home_XG", "att_away_XG", "def_away_XG", "sample_weight",
    ]
    result = stats[cols].fillna(1.0)
    result = result.replace([np.inf, -np.inf], 1.0)
    return result
 
 
def expected_goals(
    df: pd.DataFrame,
    home_team: str,
    away_team: str,
    blend: float = 0.20,
    mode: str = "hybrid",
) -> Tuple[float, float]:
    """Stima lambda (gol attesi) per casa e trasferta.
 
    `blend` è lo shrinkage minimo verso la media di lega; viene aumentato
    automaticamente per squadre con poche partite giocate (campione piccolo),
    per evitare stime estreme a inizio stagione.
    """
    if mode == "hybrid":
        goals_h, goals_a = expected_goals(df, home_team, away_team, blend=blend, mode="goals")
        xg_h, xg_a = expected_goals(df, home_team, away_team, blend=blend, mode="xg")
        return 0.55 * goals_h + 0.45 * xg_h, 0.55 * goals_a + 0.45 * xg_a

    base = _league_baselines(df)
    td = _team_strengths(df)
    th = td[td["team"] == home_team]
    ta = td[td["team"] == away_team]
 
    fallback = base.get("xgpt", 1.2) if mode == "xg" else base.get("gpt", 1.2)
    if th.empty or ta.empty:
        return fallback, fallback
 
    if mode == "xg":
        gpt = base.get("xgpt", 1.3)
        att_h, def_h = float(th["att_home_XG"].iloc[0]), float(th["def_home_XG"].iloc[0])
        att_a, def_a = float(ta["att_away_XG"].iloc[0]), float(ta["def_away_XG"].iloc[0])
    else:
        gpt = base.get("gpt", 1.3)
        att_h, def_h = float(th["att_home_G"].iloc[0]), float(th["def_home_G"].iloc[0])
        att_a, def_a = float(ta["att_away_G"].iloc[0]), float(ta["def_away_G"].iloc[0])
 
    lam_h = gpt * att_h * def_a
    lam_a = gpt * att_a * def_h
 
    # Shrinkage extra se una delle due squadre ha giocato poche partite
    # (sample_weight basso -> più incertezza -> più peso alla media di lega)
    min_sample = min(float(th["sample_weight"].iloc[0]), float(ta["sample_weight"].iloc[0]))
    extra_shrink = max(0.0, (5.0 - min_sample) / 5.0) * 0.3 if min_sample < 5.0 else 0.0
    eff_blend = min(0.8, blend + extra_shrink)
 
    lam_h = (1 - eff_blend) * lam_h + eff_blend * gpt
    lam_a = (1 - eff_blend) * lam_a + eff_blend * gpt
 
    lam_h = float(np.clip(lam_h, 0.2, 3.5))
    lam_a = float(np.clip(lam_a, 0.2, 3.5))
    return lam_h, lam_a
 
 
def dixon_coles_matrix(
    lam_h: float,
    lam_a: float,
    rho: float = 0.05,
    max_goals: int = 8,
) -> np.ndarray:
    """Matrice congiunta P(gol_casa=i, gol_trasferta=j) con correzione Dixon-Coles.
 
    Correzione applicata secondo Dixon & Coles (1997):
        tau(0,0) = 1 - lam_h*lam_a*rho
        tau(0,1) = 1 + lam_h*rho     (i=0 casa, j=1 trasferta -> dipende da lam_h)
        tau(1,0) = 1 + lam_a*rho     (i=1 casa, j=0 trasferta -> dipende da lam_a)
        tau(1,1) = 1 - rho
    """
    ks = np.arange(0, max_goals + 1)
    factorials = np.array([math.factorial(k) for k in ks], dtype=float)
 
    px = np.exp(-lam_h) * np.power(lam_h, ks) / factorials
    py = np.exp(-lam_a) * np.power(lam_a, ks) / factorials
    P = np.outer(px, py)
 
    corr = np.ones_like(P)
    if -0.25 <= rho <= 0.25:
        corr[0, 0] = 1 - (lam_h * lam_a) * rho
        if P.shape[1] > 1:
            corr[0, 1] = 1 + lam_h * rho
        if P.shape[0] > 1:
            corr[1, 0] = 1 + lam_a * rho
        if P.shape[0] > 1 and P.shape[1] > 1:
            corr[1, 1] = 1 - rho
 
    P = P * corr
    P = np.clip(P, 0, None)  # rho alto in teoria potrebbe rendere negativa qualche cella
    P = P / P.sum()
    return P
 
 
def goal_market_probs(P: np.ndarray) -> Dict[str, object]:
    max_g = P.shape[0] - 1
    tot = np.zeros(max_g * 2 + 1)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            tot[i + j] += P[i, j]
 
    home_goals = P.sum(axis=1)
    away_goals = P.sum(axis=0)
    btts = 1.0 - (home_goals[0] + away_goals[0] - P[0, 0])
 
    def ou(k: float) -> float:
        thresh = int(np.floor(k))
        return float(tot[thresh + 1:].sum())
 
    ou_dict = {}
    for line in [0.5, 1.5, 2.5, 3.5, 4.5]:
        over = ou(line)
        ou_dict[f"Under {line}"] = 1 - over
        ou_dict[f"Over {line}"] = over
 
    return {
        "total_goals_dist": tot,
        "home_goals_dist": home_goals,
        "away_goals_dist": away_goals,
        "btts": btts,
        "ou": ou_dict,
        "joint": P,
    }
 
 
def predict_goals_distribution(
    df: pd.DataFrame,
    home_team: str,
    away_team: str,
    rho: float = 0.05,
    max_goals: int = 8,
    mode: str = "hybrid",
    calibration_factor: float = 1.0,
) -> Dict[str, object]:
    """Distribuzione dei gol con una calibrazione globale opzionale."""
    lam_h, lam_a = expected_goals(df, home_team, away_team, mode=mode)
    calibration_factor = float(np.clip(calibration_factor, 0.92, 1.08))
    lam_h = float(np.clip(lam_h * calibration_factor, 0.2, 3.5))
    lam_a = float(np.clip(lam_a * calibration_factor, 0.2, 3.5))
    P = dixon_coles_matrix(lam_h, lam_a, rho=rho, max_goals=max_goals)
    out = goal_market_probs(P)
    out["lambda_home"] = lam_h
    out["lambda_away"] = lam_a
    return out


def adaptive_goal_calibration(
    df: pd.DataFrame,
    validation_matches: int = 60,
    min_history_matches: int = 20,
) -> Dict[str, object]:
    """Calibra i gol usando solo risultati precedenti a ogni match verificato.

    Quando il CSV viene aggiornato, il fattore viene ricalcolato: il modello
    evolve sui nuovi risultati senza usare informazioni del futuro.
    """
    games = df.sort_values("date").reset_index(drop=True)
    if len(games) < min_history_matches + 8:
        return {
            "enabled": False, "factor": 1.0, "sample_size": 0,
            "message": f"Servono almeno {min_history_matches + 8} partite per l'apprendimento controllato.",
        }

    start = max(min_history_matches, len(games) - validation_matches)
    expected_totals: list[float] = []
    actual_totals: list[float] = []
    over_under_hits: list[bool] = []
    for index in range(start, len(games)):
        history = games.iloc[:index]
        match = games.iloc[index]
        lam_h, lam_a = expected_goals(history, match["home_team"], match["away_team"])
        predicted_total = lam_h + lam_a
        actual_total = float(match["home_score"] + match["away_score"])
        expected_totals.append(predicted_total)
        actual_totals.append(actual_total)
        over_under_hits.append((predicted_total >= 2.5) == (actual_total >= 3.0))

    predicted_mean = float(np.mean(expected_totals))
    actual_mean = float(np.mean(actual_totals))
    raw_factor = actual_mean / predicted_mean if predicted_mean > 0 else 1.0
    reliability = min(0.75, len(actual_totals) / 100)
    factor = float(np.clip(1 + (raw_factor - 1) * reliability, 0.92, 1.08))
    mae = float(np.mean(np.abs(np.array(actual_totals) - np.array(expected_totals))))
    return {
        "enabled": True,
        "factor": factor,
        "sample_size": len(actual_totals),
        "predicted_goals": predicted_mean,
        "actual_goals": actual_mean,
        "goal_mae": mae,
        "ou_accuracy": float(np.mean(over_under_hits)),
        "message": "Calibrazione aggiornata dai risultati presenti nel CSV.",
    }
 
 
def predict_1x2_from_matrix(P: np.ndarray) -> Dict[str, float]:
    home_win = np.tril(P, -1).sum()
    away_win = np.triu(P, 1).sum()
    draw = np.trace(P)
    return {"1": float(home_win), "X": float(draw), "2": float(away_win)}


def match_recommendations(
    one_x_two: Dict[str, float],
    markets: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    """Restituisce tre indicazioni leggibili, basate solo sui mercati utili.

    Non viene scelto il mercato matematicamente più lontano dal 50% fra tutte
    le soglie: quel criterio favoriva quasi sempre Under 4.5 e produceva un
    consiglio visivamente identico per qualsiasi incontro.
    """
    outcome_key, outcome_probability = max(one_x_two.items(), key=lambda item: item[1])
    outcome_names = {"1": "Vittoria casa (1)", "X": "Pareggio (X)", "2": "Vittoria trasferta (2)"}

    over_25 = float(markets["Over 2.5"])
    under_25 = 1 - over_25
    # Un semplice taglio al 50% etichetta come Under anche match quasi in
    # perfetto equilibrio (ad es. 51% Under / 49% Over). Richiediamo invece
    # un vantaggio minimo di quattro punti percentuali prima di proporre una
    # direzione: il modello resta informativo senza forzare un Under debole.
    if over_25 >= 0.54:
        goals_label, goals_probability = "Over 2.5", over_25
    elif under_25 >= 0.54:
        goals_label, goals_probability = "Under 2.5", under_25
    else:
        goals_label, goals_probability = "Linea 2.5 equilibrata", max(over_25, under_25)

    btts_yes = float(markets["btts"])
    btts_label, btts_probability = (
        ("Gol (entrambe segnano)", btts_yes)
        if btts_yes >= 0.5
        else ("No Gol", 1 - btts_yes)
    )

    def confidence(probability: float) -> str:
        if probability >= 0.68:
            return "Alta"
        if probability >= 0.58:
            return "Media"
        return "Bassa"

    return {
        "esito": {
            "label": outcome_names[outcome_key],
            "probability": outcome_probability,
            "confidence": confidence(outcome_probability),
        },
        "gol": {
            "label": goals_label,
            "probability": goals_probability,
            "confidence": "Equilibrata" if goals_label == "Linea 2.5 equilibrata" else confidence(goals_probability),
        },
        "btts": {
            "label": btts_label,
            "probability": btts_probability,
            "confidence": confidence(btts_probability),
        },
    }


# ============================================================
# Notizie live (RSS)
# ============================================================

def fetch_match_news(home_team: str, away_team: str, limit: int = 10) -> list[Dict[str, str]]:
    """Recupera gli ultimi titoli sul match da un feed RSS pubblico.

    Il feed è una ricerca italiana Google News: non effettua scraping delle
    pagine degli editori e conserva soltanto titolo, data, fonte e link.
    """
    teams = [team.strip() for team in (home_team, away_team) if team and team.strip()]
    if not teams:
        raise ValueError("Inserisci almeno una squadra o un argomento da cercare.")
    query = " ".join(f'"{team}"' for team in teams) + " calcio"
    params = {"q": query, "hl": "it", "gl": "IT", "ceid": "IT:it"}
    url = f"https://news.google.com/rss/search?{urlencode(params)}"
    response = requests.get(
        url,
        timeout=8,
        headers={"User-Agent": "MatchScope/1.0 RSS reader"},
    )
    response.raise_for_status()

    root = ET.fromstring(response.content)
    news: list[Dict[str, str]] = []
    for item in root.findall("./channel/item")[:limit]:
        title = html.unescape(item.findtext("title", default="Titolo non disponibile")).strip()
        link = item.findtext("link", default="").strip()
        source = html.unescape(item.findtext("source", default="Google News")).strip()
        pub_date = item.findtext("pubDate", default="").strip()
        try:
            published = parsedate_to_datetime(pub_date).astimezone().strftime("%d/%m/%Y %H:%M")
        except (TypeError, ValueError, IndexError):
            published = pub_date or "Data non disponibile"

        if link:
            news.append({"title": title, "link": link, "source": source, "published": published})
    return news


# ============================================================
# Classifiche live
# ============================================================

LIVE_LEAGUES = {
    "serie_a": {"name": "Serie A", "country": "Italia", "espn_code": "ita.1", "limit": 5},
    "serie_b": {"name": "Serie B", "country": "Italia", "espn_code": "ita.2", "limit": 5},
    "laliga": {"name": "LaLiga", "country": "Spagna", "espn_code": "esp.1", "limit": 5},
    "bundesliga": {"name": "Bundesliga", "country": "Germania", "espn_code": "ger.1", "limit": 5},
    "ligue_1": {"name": "Ligue 1", "country": "Francia", "espn_code": "fra.1", "limit": 5},
    "premier_league": {"name": "Premier League", "country": "Inghilterra", "espn_code": "eng.1", "limit": 5},
    "champions_league": {"name": "Champions League", "country": "UEFA", "espn_code": "uefa.champions", "limit": 8},
    "europa_league": {"name": "Europa League", "country": "UEFA", "espn_code": "uefa.europa", "limit": 8},
    "conference_league": {"name": "Conference League", "country": "UEFA", "espn_code": "uefa.europa.conf", "limit": 8},
}

# Codici ufficiali dell'API football-data.org. La disponibilità effettiva di
# ogni torneo dipende dal piano associato alla chiave dell'utente.
FOOTBALL_DATA_COMPETITIONS = {
    "Serie A": "SA",
    "Premier League": "PL",
    "LaLiga": "PD",
    "Bundesliga": "BL1",
    "Ligue 1": "FL1",
    "Champions League": "CL",
}


def fetch_football_data_results(api_key: str, competition_code: str) -> pd.DataFrame:
    """Scarica i risultati conclusi della stagione corrente da football-data.org.

    Restituisce direttamente le cinque colonne minime usate dal modello. I
    dettagli del token restano esclusivamente nella variabile d'ambiente e non
    vengono mai inclusi in messaggi di errore o tabelle.
    """
    if not api_key:
        raise ValueError("Manca la chiave FOOTBALL_DATA_API_KEY in Render.")

    response = requests.get(
        f"https://api.football-data.org/v4/competitions/{competition_code}/matches",
        params={"status": "FINISHED"},
        headers={"X-Auth-Token": api_key},
        timeout=15,
    )
    if response.status_code in (401, 403):
        raise ValueError("La chiave non è valida oppure questo campionato non è incluso nel piano API.")
    if response.status_code == 429:
        raise ValueError("Limite API raggiunto: aspetta un minuto prima di riprovare.")
    response.raise_for_status()

    matches = response.json().get("matches", [])
    rows = []
    for match in matches:
        score = match.get("score", {}).get("fullTime", {})
        home_score, away_score = score.get("home"), score.get("away")
        if home_score is None or away_score is None:
            continue
        rows.append({
            "date": match.get("utcDate"),
            "home_team": match.get("homeTeam", {}).get("name"),
            "away_team": match.get("awayTeam", {}).get("name"),
            "home_score": home_score,
            "away_score": away_score,
            "competition": match.get("competition", {}).get("name"),
            "round": match.get("matchday"),
            "season": match.get("season", {}).get("startDate", "")[:4],
        })
    if not rows:
        raise ValueError("Nessun risultato concluso disponibile per questo campionato.")
    return pd.DataFrame(rows)


def _fetch_one_live_standing(league_key: str, limit: int, refresh_token: str = "") -> Dict[str, object]:
    league = LIVE_LEAGUES[league_key]
    url = f"https://site.api.espn.com/apis/v2/sports/soccer/{league['espn_code']}/standings"
    try:
        # Il feed pubblico risponde senza credenziali: non inviare un User-Agent
        # applicativo, perché alcuni edge ESPN lo rifiutano con 403.
        # Il token cambia ad ogni refresh manuale: impedisce a cache intermedie
        # di restituire lo stesso payload già mostrato pochi istanti prima.
        response = requests.get(
            url,
            params={"_": refresh_token} if refresh_token else None,
            timeout=8,
        )
        response.raise_for_status()
        payload = response.json()
        entries = payload["children"][0]["standings"]["entries"]
        rows = []
        for entry in entries[:limit]:
            stats = {stat["name"]: stat.get("displayValue", "-") for stat in entry.get("stats", [])}
            team = entry.get("team", {})
            rows.append({
                "pos": stats.get("rank", str(len(rows) + 1)),
                "team": team.get("shortDisplayName") or team.get("displayName", "Squadra"),
                "played": stats.get("gamesPlayed", "-"),
                "points": stats.get("points", "-"),
            })
        if not rows:
            raise ValueError("Classifica non disponibile")
        return {**league, "rows": rows, "error": None}
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        return {**league, "rows": [], "error": str(exc)}


def fetch_live_standings(refresh_token: str = "") -> Dict[str, Dict[str, object]]:
    """Recupera in parallelo le prime posizioni, con limiti per competizione.

    `refresh_token` viene usato soltanto per distinguere un aggiornamento
    manuale e richiedere una risposta fresca al provider.
    """
    results: Dict[str, Dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=len(LIVE_LEAGUES)) as executor:
        futures = {
            executor.submit(_fetch_one_live_standing, key, int(league["limit"]), refresh_token): key
            for key, league in LIVE_LEAGUES.items()
        }
        for future in as_completed(futures):
            key = futures[future]
            results[key] = future.result()
    return results
 
 
# ============================================================
# Export Excel
# ============================================================
 
def export_excel_bytes(**tables: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as xw:
        for name, table in tables.items():
            if isinstance(table, pd.DataFrame) and not table.empty:
                sheet = str(name)[:31]
                table.to_excel(xw, index=False, sheet_name=sheet)
    buf.seek(0)
    return buf.getvalue()
 


def backtest_walk_forward(df: pd.DataFrame, min_history: int = 60, rho: float = 0.05) -> Dict[str, object]:
    """Verifica onesta: ogni pronostico usa solo partite precedenti."""
    games = df.sort_values("date").reset_index(drop=True)
    rows = []
    for index in range(min_history, len(games)):
        history, match = games.iloc[:index], games.iloc[index]
        gd = predict_goals_distribution(history, match["home_team"], match["away_team"], rho=rho)
        p = predict_1x2_from_matrix(gd["joint"])
        y = "1" if match["home_score"] > match["away_score"] else "X" if match["home_score"] == match["away_score"] else "2"
        total = match["home_score"] + match["away_score"]
        rows.append({
            "brier": sum((p[k] - (k == y)) ** 2 for k in p),
            "logloss": -math.log(max(p[y], 1e-9)),
            "hit": max(p, key=p.get) == y,
            "over_hit": (gd["ou"]["Over 2.5"] >= 0.5) == (total >= 3),
            "gg_hit": (gd["btts"] >= 0.5) == (match["home_score"] > 0 and match["away_score"] > 0),
        })
    if not rows:
        return {"matches": 0}
    r = pd.DataFrame(rows)
    return {"matches": len(r), "hit_rate": float(r.hit.mean()), "brier": float(r.brier.mean()),
            "logloss": float(r.logloss.mean()), "over_accuracy": float(r.over_hit.mean()),
            "gg_accuracy": float(r.gg_hit.mean())}


def volume_threshold_probs(expected: float, lines=(0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5)) -> Dict[str, float]:
    """Probabilita Over per soglie di tiri/corner dato l'atteso di volume."""
    lam = max(float(expected), 0.01)
    out = {}
    for line in lines:
        k = int(math.floor(line))
        cdf = sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1))
        out[f"Over {line}"] = 1.0 - cdf
    return out


def implied_probs_no_margin(odds: Dict[str, float]) -> Dict[str, float]:
    """Probabilita implicite ripulite dal margine del bookmaker."""
    inv = {k: 1.0 / v for k, v in odds.items() if v and v > 1}
    total = sum(inv.values()) or 1.0
    return {k: v / total for k, v in inv.items()}


def selection_value(probability: float, odds: float) -> Dict[str, float]:
    """Quota equa, valore atteso e soglia minima per una selezione."""
    p = float(np.clip(probability, 0.001, 0.999))
    return {"fair_odds": 1.0 / p, "ev": p * odds - 1.0, "min_odds": 1.0 / p}


def blend_with_market(model_probs: Dict[str, float], odds: Dict[str, float], model_weight: float = 0.6) -> Dict[str, float]:
    """Miscela probabilita modello e mercato ripulito dal margine."""
    market = implied_probs_no_margin(odds)
    w = float(np.clip(model_weight, 0.0, 1.0))
    blended = {k: w * model_probs.get(k, 0.0) + (1 - w) * market.get(k, 0.0) for k in model_probs}
    total = sum(blended.values()) or 1.0
    return {k: v / total for k, v in blended.items()}


def data_quality_report(df: pd.DataFrame) -> Dict[str, object]:
    """Controlli base: duplicati, xG mancanti, ultima data disponibile."""
    dup = int(df.duplicated(subset=["date", "home_team", "away_team"]).sum())
    missing_xg = int(df[["home_xg", "away_xg"]].isna().sum().sum()) if "home_xg" in df else None
    return {"matches": len(df), "duplicates": dup, "missing_xg_cells": missing_xg,
            "latest_date": str(df["date"].max().date()) if len(df) else None,
            "teams": int(len(set(df.home_team) | set(df.away_team)))}


def compute_home_away_tables(df: pd.DataFrame, schema: PointSchema = PointSchema()):
    """Classifiche separate casa e trasferta, stessa struttura della totale."""
    home_only = df.copy()
    # compute_table su sottoinsiemi: per la casa servono solo righe home,
    # ma la funzione usa entrambe le colonne; costruiamo viste dedicate.
    def _table(rows):
        g = rows.groupby("team", as_index=False).agg(
            GP=("gf", "count"), W=("W", "sum"), D=("D", "sum"), L=("L", "sum"),
            GF=("gf", "sum"), GA=("ga", "sum"))
        g["GD"] = g["GF"] - g["GA"]
        g["Pts"] = g["W"] * schema.win + g["D"] * schema.draw + g["L"] * schema.loss
        g["PPG"] = g["Pts"] / g["GP"].replace(0, 1)
        g = g.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
        g.insert(0, "Pos", range(1, len(g) + 1))
        return g
    home_rows = pd.DataFrame({"team": df.home_team, "gf": df.home_score, "ga": df.away_score})
    away_rows = pd.DataFrame({"team": df.away_team, "gf": df.away_score, "ga": df.home_score})
    for rows in (home_rows, away_rows):
        rows["W"] = (rows.gf > rows.ga).astype(int)
        rows["D"] = (rows.gf == rows.ga).astype(int)
        rows["L"] = (rows.gf < rows.ga).astype(int)
    return _table(home_rows), _table(away_rows)
