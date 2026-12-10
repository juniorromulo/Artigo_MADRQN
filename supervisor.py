"""
Supervisor com VDN.

Coordena os agentes independentes só durante o treinamento:
    1. Guarda episódios completos gerados pelos agentes.
    2. De tempos em tempos amostra um episódio e refaz os estados ocultos.
    3. Calcula Q_global = soma dos Q_i.
    4. Usa as redes-alvo para o alvo TD.
    5. Propaga a perda pelas redes principais dos agentes.

Referência:
    Sunehag et al. (2018), "Value-Decomposition Networks For Cooperative
    Multi-Agent Learning Based On Team Reward"
"""

import random
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from network import DRQN


class EpisodeBuffer:
    """
    Guarda episódios completos para o supervisor.

    Cada episódio é uma lista de passos com os dados de todos os agentes:
        obs:          {zona: observação}
        actions:      {zona: ação tomada}
        joint_reward: soma das recompensas individuais
        next_obs:     {zona: próxima observação}
        dones:        {zona: fim do episódio na zona}
    """

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)
        self._current_episode: List[dict] = []

    def push_step(self, obs_dict: dict, action_dict: dict,
                  joint_reward: float, next_obs_dict: dict,
                  done_dict: dict) -> None:
        """Adiciona um passo ao episódio atual."""
        self._current_episode.append({
            "obs": {z: o.copy() if o is not None else None for z, o in obs_dict.items()},
            "actions": action_dict.copy(),
            "joint_reward": joint_reward,
            "next_obs": {z: o.copy() if o is not None else None for z, o in next_obs_dict.items()},
            "dones": done_dict.copy(),
        })

    def end_episode(self) -> None:
        """Fecha o episódio atual e o coloca no buffer."""
        if self._current_episode:
            self.buffer.append(self._current_episode)
            self._current_episode = []

    def sample(self) -> Optional[List[dict]]:
        """Sorteia um episódio do buffer."""
        if len(self.buffer) == 0:
            return None
        return random.choice(self.buffer)

    def __len__(self):
        return len(self.buffer)


class VDNSupervisor:
    """
    Supervisor centralizado com VDN.

    Não tem rede própria: usa as redes (principal e alvo) dos agentes.

        Q_global = soma_i Q_i(h_i, a_i)
        y        = r + gamma * soma_i max_a' Q_i_alvo(h'_i, a')
        perda    = (y - Q_global)^2

    Args:
        agent_networks: {zona: {"online": DRQN, "target": DRQN}}
        zone_names: zonas dos agentes.
        gamma: fator de desconto.
        learning_rate: taxa de aprendizado do supervisor.
        target_update_freq: a cada quantos updates copia online -> alvo.
        grad_clip: norma máxima do gradiente.
        episode_buffer_capacity: tamanho do buffer de episódios.
        device: "cpu" ou "cuda".
    """

    def __init__(self, agent_networks: Dict[str, Dict[str, DRQN]],
                 zone_names: List[str],
                 gamma: float = 0.99,
                 learning_rate: float = 1e-4,
                 target_update_freq: int = 100,
                 grad_clip: float = 0.5,
                 episode_buffer_capacity: int = 500,
                 device: str = "cpu"):

        self.agent_networks = agent_networks
        self.zone_names = zone_names
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.grad_clip = grad_clip
        self.device = device

        self.episode_buffer = EpisodeBuffer(capacity=episode_buffer_capacity)

        self._vdn_step_count = 0

        # Um otimizador só, com os parâmetros de todas as redes principais
        all_params = []
        for zone in zone_names:
            all_params.extend(agent_networks[zone]["online"].parameters())
        self.optimizer = torch.optim.Adam(all_params, lr=learning_rate)

    # -----------------------------------------------------------------
    # Armazenamento
    # -----------------------------------------------------------------

    def store_step(self, obs_dict: dict, action_dict: dict,
                   rewards_dict: dict, next_obs_dict: dict,
                   done_dict: dict) -> None:
        """Guarda um passo. A recompensa conjunta é a soma das individuais."""
        joint_reward = sum(rewards_dict.values())
        self.episode_buffer.push_step(
            obs_dict, action_dict, joint_reward, next_obs_dict, done_dict
        )

    def end_episode(self) -> None:
        self.episode_buffer.end_episode()

    # -----------------------------------------------------------------
    # Treinamento
    # -----------------------------------------------------------------

    def train_vdn(self, n_updates: int = 1) -> Optional[float]:
        """
        Faz n_updates atualizações, cada uma sobre um episódio sorteado.

        Returns:
            Perda média, ou None se o buffer estiver vazio.
        """
        if len(self.episode_buffer) == 0:
            return None

        total_loss = 0.0
        valid_updates = 0

        for _ in range(n_updates):
            episode = self.episode_buffer.sample()
            if episode is None or len(episode) < 2:
                continue

            loss = self._vdn_update_on_episode(episode)
            if loss is not None:
                total_loss += loss
                valid_updates += 1

                self._vdn_step_count += 1
                if self._vdn_step_count % self.target_update_freq == 0:
                    self._update_all_targets()

        if valid_updates == 0:
            return None
        return total_loss / valid_updates

    def _vdn_update_on_episode(self, episode: List[dict]) -> Optional[float]:
        """
        Atualização VDN passo a passo sobre um episódio.

        Os estados ocultos são desconectados do grafo (detach) a cada passo,
        então o gradiente não atravessa o episódio inteiro. Sem isso os
        gradientes explodiam.
        """
        for zone in self.zone_names:
            self.agent_networks[zone]["online"].train()

        hidden_online = {}
        hidden_target = {}
        for zone in self.zone_names:
            net_online = self.agent_networks[zone]["online"]
            net_target = self.agent_networks[zone]["target"]
            hidden_online[zone] = net_online.init_hidden(1, self.device)
            hidden_target[zone] = net_target.init_hidden(1, self.device)

        total_loss = 0.0
        n_steps = 0

        for t in range(len(episode) - 1):
            step = episode[t]
            next_step = episode[t + 1]

            joint_reward = step["joint_reward"]
            all_done = all(step["dones"].get(z, True) for z in self.zone_names)

            # Q_global com as redes principais e soma dos max Q com as redes-alvo
            q_global = torch.tensor(0.0, device=self.device)
            q_target_global = torch.tensor(0.0, device=self.device)
            has_active_zone = False

            for zone in self.zone_names:
                obs = step["obs"].get(zone)
                action = step["actions"].get(zone)
                next_obs = step["next_obs"].get(zone)

                if obs is None or action is None:
                    # zona sem evento neste passo
                    continue

                has_active_zone = True
                net_online = self.agent_networks[zone]["online"]
                net_target = self.agent_networks[zone]["target"]

                h_on = tuple(h.detach() for h in hidden_online[zone])

                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
                obs_t = obs_t.unsqueeze(0).unsqueeze(0)  # (1, 1, obs_dim)

                q_values, new_h_on = net_online(obs_t, h_on)
                hidden_online[zone] = tuple(h.detach() for h in new_h_on)

                q_i = q_values[0, 0, action]
                q_global = q_global + q_i

                if next_obs is not None:
                    next_obs_t = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
                    next_obs_t = next_obs_t.unsqueeze(0).unsqueeze(0)

                    with torch.no_grad():
                        q_target_values, new_h_tgt = net_target(
                            next_obs_t, hidden_target[zone]
                        )
                        hidden_target[zone] = new_h_tgt
                        max_q_i = q_target_values[0, 0, :].max()
                        q_target_global = q_target_global + max_q_i

            if not has_active_zone:
                continue

            done_mask = 0.0 if all_done else 1.0
            y = joint_reward + self.gamma * q_target_global * done_mask

            step_loss = F.mse_loss(q_global, y.detach())

            if torch.isnan(step_loss) or torch.isinf(step_loss):
                continue

            self.optimizer.zero_grad()
            step_loss.backward()
            for zone in self.zone_names:
                torch.nn.utils.clip_grad_norm_(
                    self.agent_networks[zone]["online"].parameters(),
                    max_norm=self.grad_clip,
                )
            self.optimizer.step()

            total_loss += step_loss.item()
            n_steps += 1

        if n_steps == 0:
            return None

        return total_loss / n_steps

    # -----------------------------------------------------------------
    # Redes-alvo
    # -----------------------------------------------------------------

    def _update_all_targets(self) -> None:
        """Copia os pesos das redes principais para as redes-alvo."""
        for zone in self.zone_names:
            online = self.agent_networks[zone]["online"]
            target = self.agent_networks[zone]["target"]
            target.load_state_dict(online.state_dict())

    def sync_targets(self) -> None:
        self._update_all_targets()

    @property
    def vdn_step_count(self) -> int:
        return self._vdn_step_count

    def __repr__(self) -> str:
        return (
            f"VDNSupervisor(zones={self.zone_names}, "
            f"episodes={len(self.episode_buffer)}, "
            f"vdn_steps={self._vdn_step_count})"
        )
