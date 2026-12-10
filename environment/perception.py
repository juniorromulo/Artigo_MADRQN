"""
Módulo de percepção.

Monta a observação de cada zona a partir do evento atual e calcula a
recompensa comparando a ação prevista pelo agente com a ação real.
"""

import numpy as np
from typing import Dict, Tuple, Optional


class PerceptionModule:
    """
    Observação de uma zona:
        [one-hot da ação | log_delta_t | hour_sin | hour_cos | dow_sin | dow_cos]

    Recompensa: +1 se o agente acertou a próxima ação, -1 se errou.
    """

    REWARD_CORRECT = 1.0
    REWARD_WRONG = -1.0

    def __init__(self, zone_action_maps: Dict[str, dict]):
        self.zone_action_maps = zone_action_maps
        # obs_dim = número de ações da zona + 5 atributos de tempo
        self.zone_obs_dims = {
            zone: len(amap) + 5
            for zone, amap in zone_action_maps.items()
        }

    def build_observation(self, zone: str, action_id: int,
                          log_delta_t: float, hour_sin: float,
                          hour_cos: float, dow_sin: float,
                          dow_cos: float) -> np.ndarray:
        """Retorna um vetor de tamanho (n_ações_da_zona + 5,)."""
        n_actions = len(self.zone_action_maps[zone])
        obs = np.zeros(n_actions + 5, dtype=np.float32)

        if 0 <= action_id < n_actions:
            obs[action_id] = 1.0

        obs[n_actions] = log_delta_t
        obs[n_actions + 1] = hour_sin
        obs[n_actions + 2] = hour_cos
        obs[n_actions + 3] = dow_sin
        obs[n_actions + 4] = dow_cos

        return obs

    def compute_reward(self, zone: str, predicted_action: int,
                       true_action: int) -> Tuple[float, bool]:
        """Returns: (recompensa, acertou)."""
        correct = (predicted_action == true_action)
        reward = self.REWARD_CORRECT if correct else self.REWARD_WRONG
        return reward, correct

    def get_obs_dim(self, zone: str) -> int:
        return self.zone_obs_dims[zone]

    def get_n_actions(self, zone: str) -> int:
        return len(self.zone_action_maps[zone])
