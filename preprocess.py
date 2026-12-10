"""
Converte o CSV bruto do CASAS em uma sequência de eventos.

Entrada (CSV bruto do atmo1, sem cabeçalho):
    date, time, sensor, value

Saída:
    datetime, sensor, action, action_id, delta_t, log_delta_t,
    hour_sin, hour_cos, dow_sin, dow_cos, zone, episode

O uso de log(1 + delta_t) como atributo de tempo segue Du et al. (2016),
"Recurrent Marked Temporal Point Processes" (KDD).

Uso:
    python preprocess.py <csv_bruto> <prefixo_saida>
    python preprocess.py ./atmo1.csv ./processed/atmo1
"""

import pandas as pd
import numpy as np
import json
import re
import sys
import os

from config import SENSOR_TO_ZONE


# =============================================================================
# Leitura
# =============================================================================

def load_raw_casas(filepath):
    """
    Lê o CSV bruto do CASAS (date, time, sensor, value, sem cabeçalho).
    OPEN/ON viram 1 e CLOSE/OFF viram 0; outros valores são descartados.
    """
    df = pd.read_csv(filepath, low_memory=False, header=None)
    df.columns = ["date", "time", "sensor", "value"]

    df["value"] = df["value"].astype(str).str.strip().str.replace("\t", "", regex=False)
    df["sensor"] = df["sensor"].astype(str).str.strip()

    # Mantém só linhas com horário no formato HH:MM:SS
    time_regex = re.compile(r"\d{2}:\d{2}:\d{2}")
    parsed = df["time"].astype(str).str.extract(r"(\d{2}:\d{2}:\d{2})")
    valid = parsed[0].notna()
    df = df[valid].copy()
    df["time"] = parsed[0][valid]

    df["datetime"] = pd.to_datetime(df["date"] + " " + df["time"])
    df.drop(columns=["date", "time"], inplace=True)

    value_map = {"OPEN": 1, "CLOSE": 0, "ON": 1, "OFF": 0}
    df["value"] = df["value"].map(value_map)
    df = df.dropna(subset=["value"]).reset_index(drop=True)
    df["value"] = df["value"].astype(int)

    return df


# =============================================================================
# Sequência de eventos
# =============================================================================

def create_event_sequence(df):
    """
    Gera a sequência de eventos com os atributos usados pelos agentes.

    Colunas criadas:
        action:          sensor + estado (ex.: "BedroomABed_ON")
        action_id:       índice global da ação
        delta_t:         segundos desde o evento anterior
        log_delta_t:     log(1 + delta_t)
        hour_sin/cos:    hora do dia em forma cíclica
        dow_sin/cos:     dia da semana em forma cíclica
        zone:            zona do sensor
        episode:         um episódio por dia
    """
    df = df.sort_values("datetime").reset_index(drop=True)

    df["action"] = df["sensor"] + "_" + df["value"].map({1: "ON", 0: "OFF"})

    # Ordenado para o mapa sair sempre igual
    unique_actions = sorted(df["action"].unique())
    action_map = {name: idx for idx, name in enumerate(unique_actions)}
    df["action_id"] = df["action"].map(action_map)

    df["delta_t"] = df["datetime"].diff().dt.total_seconds().fillna(0.0)
    df["log_delta_t"] = np.log1p(df["delta_t"])

    hour_frac = df["datetime"].dt.hour + df["datetime"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour_frac / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour_frac / 24.0)

    dow = df["datetime"].dt.dayofweek.astype(float)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    df["zone"] = df["sensor"].map(SENSOR_TO_ZONE).fillna("unknown")

    # Novo episódio sempre que a data muda
    date_changed = df["datetime"].dt.date != df["datetime"].dt.date.shift(1)
    df["episode"] = date_changed.cumsum() - 1

    return df, action_map


# =============================================================================
# Gravação
# =============================================================================

def save_processed(df, action_map, output_prefix):
    """Grava a sequência de eventos e o mapa de ações, e imprime um resumo."""
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)

    cols = [
        "datetime", "sensor", "action", "action_id",
        "delta_t", "log_delta_t",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "zone", "episode",
    ]
    df[cols].to_csv(f"{output_prefix}_events.csv", index=False)

    with open(f"{output_prefix}_action_map.json", "w") as f:
        json.dump(action_map, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  PREPROCESSAMENTO CONCLUÍDO")
    print(f"{'='*60}")
    print(f"  Eventos totais:   {len(df):,}")
    print(f"  Ações únicas:     {len(action_map)}")
    print(f"  Episódios (dias): {df['episode'].nunique()}")
    print(f"  Período:          {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"  Delta-t mediano:  {df['delta_t'].median():.1f}s")
    print(f"  Delta-t máximo:   {df['delta_t'].max():.0f}s ({df['delta_t'].max()/3600:.1f}h)")

    print(f"\n  Eventos por zona:")
    for zone, count in df["zone"].value_counts().items():
        pct = 100 * count / len(df)
        print(f"    {zone:15s}: {count:6,} ({pct:5.1f}%)")

    print(f"\n  Top 10 ações mais frequentes:")
    for action, count in df["action"].value_counts().head(10).items():
        pct = 100 * count / len(df)
        print(f"    {action:35s}: {count:6,} ({pct:5.1f}%)")

    print(f"\n  Arquivos salvos:")
    print(f"    {output_prefix}_events.csv")
    print(f"    {output_prefix}_action_map.json")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else "atmo1.csv"
    output_prefix = sys.argv[2] if len(sys.argv) > 2 else "atmo1"

    print(f"Carregando dados de {filepath}...")
    df = load_raw_casas(filepath)

    print(f"Criando event sequence ({len(df):,} eventos brutos)...")
    df, action_map = create_event_sequence(df)

    save_processed(df, action_map, output_prefix)
