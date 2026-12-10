"""
Módulo de dinâmicas.

Faz o ambiente andar no tempo: separa os eventos de cada zona em uma
timeline, avança evento a evento dentro do episódio (um dia) e registra
as transições de cômodo.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


class DynamicsModule:
    """
    Cada zona tem sua própria timeline e seu próprio cursor dentro do
    episódio atual.
    """

    def __init__(self, events_df: pd.DataFrame, zone_action_maps: Dict[str, dict]):
        self.full_df = events_df.copy()
        self.zone_action_maps = zone_action_maps

        # Eventos separados por zona
        self._zone_dfs: Dict[str, pd.DataFrame] = {}
        for zone in zone_action_maps:
            zone_df = events_df[events_df["zone"] == zone].copy()
            zone_df = zone_df.reset_index(drop=True)
            self._zone_dfs[zone] = zone_df

        # Posição de cada zona dentro do episódio
        self._zone_cursors: Dict[str, int] = {z: 0 for z in zone_action_maps}

        self._current_episode: Optional[int] = None

        # Eventos do episódio atual, por zona (preenchido no reset)
        self._episode_zone_dfs: Dict[str, pd.DataFrame] = {}

        self._transition_history: List[Tuple[str, str, float]] = []

    # -----------------------------------------------------------------
    # Episódios
    # -----------------------------------------------------------------

    def get_episodes(self, zone: Optional[str] = None) -> list:
        """Lista de episódios. Com zone, só os que têm eventos nessa zona."""
        if zone is None:
            return sorted(self.full_df["episode"].unique().tolist())
        else:
            df = self._zone_dfs.get(zone, pd.DataFrame())
            return sorted(df["episode"].unique().tolist())

    def get_episode_events(self, zone: str) -> pd.DataFrame:
        return self._episode_zone_dfs.get(zone, pd.DataFrame())

    # -----------------------------------------------------------------
    # Reset e avanço
    # -----------------------------------------------------------------

    def reset(self, episode_id: int) -> Dict[str, Optional[dict]]:
        """
        Carrega um episódio e volta os cursores para o início.

        Returns:
            {zona: primeiro evento da zona, ou None se ela não tiver eventos}
        """
        self._current_episode = episode_id
        self._transition_history = []
        first_events = {}

        for zone in self.zone_action_maps:
            zone_df = self._zone_dfs[zone]
            ep_df = zone_df[zone_df["episode"] == episode_id].reset_index(drop=True)
            self._episode_zone_dfs[zone] = ep_df
            self._zone_cursors[zone] = 0

            if len(ep_df) > 0:
                first_events[zone] = self._row_to_event(zone, ep_df.iloc[0])
            else:
                first_events[zone] = None

        return first_events

    def step(self, zone: str) -> Tuple[Optional[dict], bool]:
        """
        Avança um evento na timeline da zona.

        Returns:
            (próximo evento ou None, episódio acabou para a zona)
        """
        ep_df = self._episode_zone_dfs.get(zone, pd.DataFrame())
        cursor = self._zone_cursors[zone] + 1
        self._zone_cursors[zone] = cursor

        if cursor >= len(ep_df):
            return None, True

        event = self._row_to_event(zone, ep_df.iloc[cursor])

        # Registra mudança de cômodo
        if cursor > 0 and cursor < len(ep_df):
            prev_zone = ep_df.iloc[cursor - 1].get("zone", zone)
            curr_zone = ep_df.iloc[cursor].get("zone", zone)
            if prev_zone != curr_zone:
                timestamp = ep_df.iloc[cursor]["datetime"]
                self._transition_history.append((prev_zone, curr_zone, timestamp))

        return event, False

    def peek_next_action(self, zone: str) -> Optional[int]:
        """
        Próxima ação real da zona, sem mover o cursor. É contra ela que a
        predição do agente é comparada. None se o episódio acabou.
        """
        ep_df = self._episode_zone_dfs.get(zone, pd.DataFrame())
        next_cursor = self._zone_cursors[zone] + 1

        if next_cursor >= len(ep_df):
            return None

        action_name = ep_df.iloc[next_cursor]["action"]
        action_map = self.zone_action_maps[zone]
        return action_map.get(action_name)

    def get_current_event(self, zone: str) -> Optional[dict]:
        ep_df = self._episode_zone_dfs.get(zone, pd.DataFrame())
        cursor = self._zone_cursors[zone]

        if cursor >= len(ep_df):
            return None

        return self._row_to_event(zone, ep_df.iloc[cursor])

    def get_zone_episode_length(self, zone: str) -> int:
        return len(self._episode_zone_dfs.get(zone, pd.DataFrame()))

    def get_remaining_steps(self, zone: str) -> int:
        total = self.get_zone_episode_length(zone)
        cursor = self._zone_cursors[zone]
        return max(0, total - cursor - 1)

    # -----------------------------------------------------------------
    # Transições de cômodo
    # -----------------------------------------------------------------

    def get_transition_history(self) -> List[Tuple[str, str, float]]:
        return self._transition_history.copy()

    def build_global_timeline(self, episode_id: int) -> pd.DataFrame:
        """Todos os eventos do episódio, de todas as zonas, em ordem de tempo."""
        return self.full_df[
            self.full_df["episode"] == episode_id
        ].sort_values("datetime").reset_index(drop=True)

    # -----------------------------------------------------------------
    # Auxiliares
    # -----------------------------------------------------------------

    def _row_to_event(self, zone: str, row: pd.Series) -> dict:
        action_map = self.zone_action_maps[zone]
        action_name = row["action"]
        action_id = action_map.get(action_name, -1)

        return {
            "action": action_name,
            "action_id": action_id,
            "log_delta_t": float(row["log_delta_t"]),
            "hour_sin": float(row["hour_sin"]),
            "hour_cos": float(row["hour_cos"]),
            "dow_sin": float(row["dow_sin"]),
            "dow_cos": float(row["dow_cos"]),
            "datetime": row["datetime"],
            "zone": zone,
        }

    @property
    def current_episode(self) -> Optional[int]:
        return self._current_episode

    def __repr__(self) -> str:
        zones_info = ", ".join(
            f"{z}:{len(df)}" for z, df in self._zone_dfs.items()
        )
        return f"DynamicsModule(episodes={len(self.get_episodes())}, zones=[{zones_info}])"
