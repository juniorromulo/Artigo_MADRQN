"""
Ambiente residencial do MADRQN.

HomeEnvironment junta os módulos de estado, percepção, dinâmicas,
interação, leis e comunicação. Cada agente enxerga só a sua zona,
através de uma ZoneView.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from .state import StateModule
from .perception import PerceptionModule
from .dynamics import DynamicsModule
from .interaction import InteractionModule
from .laws import LawsModule
from .communication import CommunicationModule


class HomeEnvironment:
    """
    Ambiente com várias zonas, uma por agente.

    Exemplo:
        env = HomeEnvironment(events_df, zone_action_maps)
        zone_views = env.get_zone_views()
        env.reset(episode_id)

        for zone, view in zone_views.items():
            obs = view.current_observation()
            while not view.done:
                action = agent.act(obs)
                obs, reward, done, info = view.step(action)
    """

    def __init__(self, events_df: pd.DataFrame,
                 zone_action_maps: Dict[str, dict]):
        """
        Args:
            events_df: eventos pré-processados (action, action_id, log_delta_t,
                hour_sin, hour_cos, dow_sin, dow_cos, zone, episode, datetime).
            zone_action_maps: {zona: {nome_da_ação: id_local}}
        """
        self.zone_names = sorted(zone_action_maps.keys())

        self.state = StateModule(self.zone_names)
        self.perception = PerceptionModule(zone_action_maps)
        self.dynamics = DynamicsModule(events_df, zone_action_maps)
        self.laws = LawsModule(zone_action_maps)
        self.interaction = InteractionModule(zone_action_maps, self.laws)
        self.communication = CommunicationModule(self.zone_names)

        self.zone_action_maps = zone_action_maps

        # Views criadas para este ambiente; são atualizadas a cada reset
        self._registered_views: list = []

    # -----------------------------------------------------------------
    # Episódio
    # -----------------------------------------------------------------

    def reset(self, episode_id: int) -> Dict[str, Optional[np.ndarray]]:
        """
        Começa um episódio (dia).

        Returns:
            {zona: primeira observação, ou None se a zona não tiver eventos}
        """
        self.state.reset()
        self.interaction.reset_log()
        self.communication.reset()

        first_events = self.dynamics.reset(episode_id)

        observations = {}
        for zone in self.zone_names:
            event = first_events.get(zone)
            if event is not None:
                obs = self.perception.build_observation(
                    zone=zone,
                    action_id=event["action_id"],
                    log_delta_t=event["log_delta_t"],
                    hour_sin=event["hour_sin"],
                    hour_cos=event["hour_cos"],
                    dow_sin=event["dow_sin"],
                    dow_cos=event["dow_cos"],
                )
                self.state.update(zone, obs)
                observations[zone] = obs
            else:
                observations[zone] = None

        for view in self._registered_views:
            view._sync(observations.get(view.zone))

        return observations

    def step(self, zone: str, predicted_action: int
             ) -> Tuple[Optional[np.ndarray], float, bool, dict]:
        """
        Um passo na zona: compara a ação prevista com a próxima ação real,
        calcula a recompensa e avança para o próximo evento.

        Returns:
            (próxima observação ou None, recompensa, done, info)
            info traz true_action, predicted_action e correct.
        """
        true_action = self.dynamics.peek_next_action(zone)

        if true_action is None:
            # não há próximo evento
            return None, 0.0, True, {"reason": "no_more_events"}

        final_action, reward, correct = self.interaction.submit_action(
            zone, predicted_action, true_action
        )

        next_event, done = self.dynamics.step(zone)

        if done or next_event is None:
            return None, reward, True, {
                "true_action": true_action,
                "predicted_action": predicted_action,
                "correct": correct,
            }

        next_obs = self.perception.build_observation(
            zone=zone,
            action_id=next_event["action_id"],
            log_delta_t=next_event["log_delta_t"],
            hour_sin=next_event["hour_sin"],
            hour_cos=next_event["hour_cos"],
            dow_sin=next_event["dow_sin"],
            dow_cos=next_event["dow_cos"],
        )

        self.state.update(zone, next_obs)

        info = {
            "true_action": true_action,
            "predicted_action": predicted_action,
            "correct": correct,
            "zone": zone,
        }

        return next_obs, reward, False, info

    # -----------------------------------------------------------------
    # Views
    # -----------------------------------------------------------------

    def get_zone_view(self, zone: str) -> "ZoneView":
        """Visão local de uma zona (observabilidade parcial do Dec-POMDP)."""
        if zone not in self.zone_names:
            raise ValueError(
                f"Zona '{zone}' não encontrada. "
                f"Zonas disponíveis: {self.zone_names}"
            )
        view = ZoneView(self, zone)
        self._registered_views.append(view)
        return view

    def get_zone_views(self) -> Dict[str, "ZoneView"]:
        return {zone: self.get_zone_view(zone) for zone in self.zone_names}

    # -----------------------------------------------------------------
    # Consultas
    # -----------------------------------------------------------------

    def get_episodes(self, zone: Optional[str] = None) -> list:
        return self.dynamics.get_episodes(zone)

    def get_obs_dim(self, zone: str) -> int:
        return self.perception.get_obs_dim(zone)

    def get_n_actions(self, zone: str) -> int:
        return self.perception.get_n_actions(zone)

    def get_metrics(self, zone: Optional[str] = None) -> dict:
        return self.interaction.get_metrics(zone)

    def __repr__(self) -> str:
        zones_info = ", ".join(
            f"{z}({self.get_n_actions(z)} ações)" for z in self.zone_names
        )
        n_eps = len(self.get_episodes())
        return f"HomeEnvironment(zones=[{zones_info}], episodes={n_eps})"


# =====================================================================
# ZoneView
# =====================================================================

class ZoneView:
    """
    O que um agente enxerga do ambiente: só a própria zona.

    Expõe reset(episode_id), step(action) e algumas propriedades
    (obs_dim, n_actions, done, episodes).
    """

    def __init__(self, env: HomeEnvironment, zone: str):
        self._env = env
        self.zone = zone
        self._done = True
        self._current_obs: Optional[np.ndarray] = None

    def _sync(self, obs: Optional[np.ndarray]) -> None:
        """Chamado pelo HomeEnvironment depois de cada reset."""
        self._current_obs = obs
        self._done = obs is None

    def reset(self, episode_id: int) -> Optional[np.ndarray]:
        """Começa um episódio e devolve a primeira observação da zona (ou None)."""
        all_obs = self._env.reset(episode_id)
        obs = all_obs.get(self.zone)
        self._done = obs is None
        self._current_obs = obs
        return obs

    def step(self, predicted_action: int
             ) -> Tuple[Optional[np.ndarray], float, bool, dict]:
        """Returns: (next_obs, reward, done, info)"""
        if self._done:
            return None, 0.0, True, {"reason": "episode_already_done"}

        next_obs, reward, done, info = self._env.step(self.zone, predicted_action)
        self._done = done
        self._current_obs = next_obs
        return next_obs, reward, done, info

    def current_observation(self) -> Optional[np.ndarray]:
        return self._current_obs

    @property
    def done(self) -> bool:
        return self._done

    @property
    def obs_dim(self) -> int:
        return self._env.get_obs_dim(self.zone)

    @property
    def n_actions(self) -> int:
        return self._env.get_n_actions(self.zone)

    @property
    def episodes(self) -> list:
        """Episódios com eventos nesta zona."""
        return self._env.get_episodes(self.zone)

    def get_episode_length(self) -> int:
        return self._env.dynamics.get_zone_episode_length(self.zone)

    def get_remaining_steps(self) -> int:
        return self._env.dynamics.get_remaining_steps(self.zone)

    def receive_message(self) -> Optional[np.ndarray]:
        """Mensagem do supervisor, se houver."""
        return self._env.communication.receive(self.zone)

    def __repr__(self) -> str:
        status = "done" if self._done else "active"
        return (
            f"ZoneView(zone='{self.zone}', obs_dim={self.obs_dim}, "
            f"n_actions={self.n_actions}, status={status})"
        )
