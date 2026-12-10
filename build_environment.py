"""
Monta os ambientes de treino, validação e teste a partir dos dados
pré-processados.
"""

import json
import pandas as pd
from typing import Dict, Tuple, Optional, Set

from config import ZONES
from environment import HomeEnvironment


def build_zone_action_maps(events_df: pd.DataFrame,
                           zones: Optional[Dict[str, list]] = None,
                           ) -> Dict[str, dict]:
    """
    Monta o espaço de ações de cada zona.

    Cada zona fica só com as ações que aparecem nos seus eventos, com
    IDs locais (0, 1, 2, ...), diferentes do ID global.

    Returns:
        {zona: {nome_da_ação: id_local}}
    """
    if zones is None:
        zones = ZONES

    zone_action_maps = {}

    for zone_name in zones:
        zone_events = events_df[events_df["zone"] == zone_name]
        local_actions = sorted(zone_events["action"].unique())

        if len(local_actions) == 0:
            continue  # zona sem eventos fica de fora

        zone_action_maps[zone_name] = {
            name: idx for idx, name in enumerate(local_actions)
        }

    return zone_action_maps


def build_train_val_test_envs(events_csv: str,
                              action_map_json: str,
                              train_ratio: float = 0.70,
                              val_ratio: float = 0.15,
                              zones: Optional[Dict[str, list]] = None,
                              selected_zones: Optional[Set[str]] = None,
                              ) -> Tuple[HomeEnvironment, HomeEnvironment,
                                         HomeEnvironment, Dict[str, dict],
                                         set, set, set]:
    """
    Divide os episódios (dias) em ordem cronológica e monta um ambiente
    para cada parte.

    Os mapas de ações vêm só do treino, e validação e teste usam os mesmos,
    para as dimensões das redes baterem.

    Args:
        events_csv: CSV de eventos pré-processados.
        action_map_json: JSON com o mapa global de ações.
        train_ratio: fração de dias para treino.
        val_ratio: fração de dias para validação. O resto vai para teste.
        zones: zonas a considerar (padrão: ZONES do config.py).
        selected_zones: se informado, usa só essas zonas.

    Returns:
        (train_env, val_env, test_env, zone_action_maps,
         train_eps, val_eps, test_eps)
    """
    events_df = pd.read_csv(events_csv)

    episodes = sorted(events_df["episode"].unique())
    n = len(episodes)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_eps = set(episodes[:train_end])
    val_eps = set(episodes[train_end:val_end])
    test_eps = set(episodes[val_end:])

    train_df = events_df[events_df["episode"].isin(train_eps)].reset_index(drop=True)
    val_df = events_df[events_df["episode"].isin(val_eps)].reset_index(drop=True)
    test_df = events_df[events_df["episode"].isin(test_eps)].reset_index(drop=True)

    zone_action_maps = build_zone_action_maps(train_df, zones)

    if selected_zones is not None:
        zone_action_maps = {
            z: m for z, m in zone_action_maps.items()
            if z in selected_zones
        }

    train_env = HomeEnvironment(train_df, zone_action_maps)
    val_env = HomeEnvironment(val_df, zone_action_maps)
    test_env = HomeEnvironment(test_df, zone_action_maps)

    return (train_env, val_env, test_env, zone_action_maps,
            train_eps, val_eps, test_eps)
