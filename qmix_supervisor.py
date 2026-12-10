"""
Supervisor com QMIX.

Mesma ideia do supervisor VDN, trocando a soma por uma rede de mistura:
    VDN:  Q_tot = soma dos Q_i
    QMIX: Q_tot = f(Q_1, ..., Q_n; s), monotônica em cada Q_i

O supervisor guarda episódios completos, refaz os estados ocultos, calcula
Q_tot com a rede de mistura e propaga a perda pelas redes dos agentes e
pela própria rede de mistura.

Referência:
    Rashid et al. (2018), "QMIX: Monotonic Value Function Factorisation
    for Deep Multi-Agent Reinforcement Learning"
"""

import random
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from network import DRQN
from qmix_network import QMIXMixingNetwork


class EpisodeBuffer:
    """Buffer de episódios, igual ao do supervisor VDN."""

    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.buffer: deque = deque(maxlen=capacity)
        self._current_episode: List[dict] = []

    def push_step(self, obs_dict: dict, action_dict: dict,
                  joint_reward: float, next_obs_dict: dict,
                  done_dict: dict) -> None:
        self._current_episode.append({
            "obs": {z: o.copy() if o is not None else None for z, o in obs_dict.items()},
            "actions": action_dict.copy(),
            "joint_reward": joint_reward,
            "next_obs": {z: o.copy() if o is not None else None for z, o in next_obs_dict.items()},
            "dones": done_dict.copy(),
        })

    def end_episode(self) -> None:
        if self._current_episode:
            self.buffer.append(self._current_episode)
            self._current_episode = []

    def sample(self) -> Optional[List[dict]]:
        if len(self.buffer) == 0:
            return None
        return random.choice(self.buffer)

    def __len__(self):
        return len(self.buffer)


class QMIXSupervisor:
    """
    Supervisor centralizado com QMIX.

        Q_tot = mistura(Q_1, ..., Q_n; s)
        y     = r + gamma * mistura_alvo(max Q_1', ..., max Q_n'; s')
        perda = (y - Q_tot)^2

    A rede de mistura é treinada junto com as redes dos agentes.

    Args:
        agent_networks: {zona: {"online": DRQN, "target": DRQN}}
        zone_names: zonas dos agentes.
        zone_obs_dims: {zona: obs_dim}
        gamma: fator de desconto.
        learning_rate: taxa de aprendizado do supervisor.
        target_update_freq: a cada quantos passos copia online -> alvo.
        grad_clip: norma máxima do gradiente.
        embed_dim: camada intermediária da rede de mistura.
        hyper_hidden_dim: camada oculta das hiper-redes.
        episode_buffer_capacity: tamanho do buffer de episódios.
        device: "cpu" ou "cuda".
    """

    def __init__(self, agent_networks: Dict[str, Dict[str, DRQN]],
                 zone_names: List[str],
                 zone_obs_dims: Dict[str, int],
                 gamma: float = 0.99,
                 learning_rate: float = 1e-4,
                 target_update_freq: int = 100,
                 grad_clip: float = 0.5,
                 embed_dim: int = 32,
                 hyper_hidden_dim: int = 64,
                 episode_buffer_capacity: int = 500,
                 device: str = "cpu"):

        self.agent_networks = agent_networks
        self.zone_names = zone_names
        self.zone_obs_dims = zone_obs_dims
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.grad_clip = grad_clip
        self.device = device

        # Estado global = observações de todas as zonas concatenadas
        self.n_agents = len(zone_names)
        self.state_dim = sum(zone_obs_dims[z] for z in zone_names)

        self.mixing_online = QMIXMixingNetwork(
            n_agents=self.n_agents,
            state_dim=self.state_dim,
            embed_dim=embed_dim,
            hyper_hidden_dim=hyper_hidden_dim,
        ).to(device)

        self.mixing_target = QMIXMixingNetwork(
            n_agents=self.n_agents,
            state_dim=self.state_dim,
            embed_dim=embed_dim,
            hyper_hidden_dim=hyper_hidden_dim,
        ).to(device)
        self.mixing_target.load_state_dict(self.mixing_online.state_dict())
        self.mixing_target.eval()

        self.episode_buffer = EpisodeBuffer(capacity=episode_buffer_capacity)

        self._qmix_step_count = 0

        # Otimizador com as redes dos agentes e a rede de mistura
        all_params = list(self.mixing_online.parameters())
        for zone in zone_names:
            all_params.extend(agent_networks[zone]["online"].parameters())
        self.optimizer = torch.optim.Adam(all_params, lr=learning_rate)

    def _build_global_state(self, obs_dict: dict) -> torch.Tensor:
        """
        Concatena as observações das zonas em um tensor (1, state_dim).
        Zona sem observação entra como vetor de zeros.
        """
        parts = []
        for zone in self.zone_names:
            obs = obs_dict.get(zone)
            if obs is not None:
                parts.append(torch.tensor(obs, dtype=torch.float32, device=self.device))
            else:
                parts.append(torch.zeros(self.zone_obs_dims[zone],
                                         dtype=torch.float32, device=self.device))
        return torch.cat(parts).unsqueeze(0)

    # -----------------------------------------------------------------
    # Armazenamento (mesma interface do VDN)
    # -----------------------------------------------------------------

    def store_step(self, obs_dict: dict, action_dict: dict,
                   rewards_dict: dict, next_obs_dict: dict,
                   done_dict: dict) -> None:
        joint_reward = sum(rewards_dict.values())
        self.episode_buffer.push_step(
            obs_dict, action_dict, joint_reward, next_obs_dict, done_dict
        )

    def end_episode(self) -> None:
        self.episode_buffer.end_episode()

    # -----------------------------------------------------------------
    # Treinamento
    # -----------------------------------------------------------------

    def train_qmix(self, n_updates: int = 1) -> Optional[float]:
        """
        Faz n_updates atualizações, cada uma sobre um episódio sorteado.

        Returns:
            Perda média, ou None se o buffer estiver vazio.
        """
        if len(self.episode_buffer) == 0:
            return None

        self.mixing_online.train()

        total_loss = 0.0
        valid_updates = 0

        for _ in range(n_updates):
            episode = self.episode_buffer.sample()
            if episode is None or len(episode) < 2:
                continue

            loss = self._qmix_update_on_episode(episode)
            if loss is not None:
                total_loss += loss
                valid_updates += 1

        if valid_updates == 0:
            return None
        return total_loss / valid_updates

    def _qmix_update_on_episode(self, episode: List[dict]) -> Optional[float]:
        """
        Atualização QMIX passo a passo sobre um episódio.

        Em cada passo: Q_i das redes principais, Q_tot pela mistura,
        max Q_i das redes-alvo, Q_tot alvo pela mistura alvo e
        perda (y - Q_tot)^2. Os estados ocultos levam detach a cada passo,
        como no VDN.
        """
        for zone in self.zone_names:
            self.agent_networks[zone]["online"].train()

        hidden_online = {}
        hidden_target = {}
        for zone in self.zone_names:
            hidden_online[zone] = self.agent_networks[zone]["online"].init_hidden(1, self.device)
            hidden_target[zone] = self.agent_networks[zone]["target"].init_hidden(1, self.device)

        total_loss = 0.0
        n_steps = 0

        for t in range(len(episode) - 1):
            step = episode[t]

            joint_reward = step["joint_reward"]
            all_done = all(step["dones"].get(z, True) for z in self.zone_names)

            q_values_list = []
            max_q_target_list = []
            has_active_zone = False

            for zone in self.zone_names:
                obs = step["obs"].get(zone)
                action = step["actions"].get(zone)
                next_obs = step["next_obs"].get(zone)

                net_online = self.agent_networks[zone]["online"]
                net_target = self.agent_networks[zone]["target"]

                if obs is None or action is None:
                    # Zona sem evento: entra com Q = 0. A mistura precisa de
                    # uma entrada de tamanho fixo, e 0 * peso = 0.
                    q_values_list.append(torch.tensor(0.0, device=self.device))
                    max_q_target_list.append(torch.tensor(0.0, device=self.device))
                    continue

                has_active_zone = True

                h_on = tuple(h.detach() for h in hidden_online[zone])

                obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device)
                obs_t = obs_t.unsqueeze(0).unsqueeze(0)

                q_all, new_h_on = net_online(obs_t, h_on)
                hidden_online[zone] = tuple(h.detach() for h in new_h_on)

                q_i = q_all[0, 0, action]
                q_values_list.append(q_i)

                if next_obs is not None:
                    next_obs_t = torch.tensor(next_obs, dtype=torch.float32, device=self.device)
                    next_obs_t = next_obs_t.unsqueeze(0).unsqueeze(0)

                    with torch.no_grad():
                        q_target_all, new_h_tgt = net_target(next_obs_t, hidden_target[zone])
                        hidden_target[zone] = new_h_tgt

                        best_action = q_target_all[0, 0, :].argmax()
                        max_q_i = q_target_all[0, 0, best_action]
                        max_q_target_list.append(max_q_i)
                else:
                    max_q_target_list.append(torch.tensor(0.0, device=self.device))

            if not has_active_zone:
                continue

            q_values_tensor = torch.stack(q_values_list).unsqueeze(0)   # (1, n_agents)
            state = self._build_global_state(step["obs"])
            q_tot = self.mixing_online(q_values_tensor, state)

            with torch.no_grad():
                max_q_target_tensor = torch.stack(max_q_target_list).unsqueeze(0)
                next_state = self._build_global_state(step["next_obs"])
                q_tot_target = self.mixing_target(max_q_target_tensor, next_state)

            done_mask = 0.0 if all_done else 1.0
            y = joint_reward + self.gamma * q_tot_target * done_mask

            step_loss = F.mse_loss(q_tot, y.detach())

            if torch.isnan(step_loss) or torch.isinf(step_loss):
                continue

            self.optimizer.zero_grad()
            step_loss.backward()

            for zone in self.zone_names:
                torch.nn.utils.clip_grad_norm_(
                    self.agent_networks[zone]["online"].parameters(),
                    max_norm=self.grad_clip,
                )
            torch.nn.utils.clip_grad_norm_(
                self.mixing_online.parameters(),
                max_norm=self.grad_clip,
            )
            self.optimizer.step()

            total_loss += step_loss.item()
            n_steps += 1

            # O contador anda por passo (e não por episódio) para ficar na
            # mesma escala do global_step dos agentes. Contando por episódio,
            # a mistura alvo quase nunca era sincronizada.
            self._qmix_step_count += 1
            if self._qmix_step_count % self.target_update_freq == 0:
                self._update_all_targets()

        if n_steps == 0:
            return None

        return total_loss / n_steps

    # -----------------------------------------------------------------
    # Redes-alvo
    # -----------------------------------------------------------------

    def _update_all_targets(self) -> None:
        """Copia os pesos online -> alvo (agentes e rede de mistura)."""
        for zone in self.zone_names:
            self.agent_networks[zone]["target"].load_state_dict(
                self.agent_networks[zone]["online"].state_dict()
            )
        self.mixing_target.load_state_dict(self.mixing_online.state_dict())

    def sync_targets(self) -> None:
        self._update_all_targets()

    # multi_train.py chama train_vdn e vdn_step_count para qualquer supervisor
    def train_vdn(self, n_updates: int = 1) -> Optional[float]:
        return self.train_qmix(n_updates)

    @property
    def vdn_step_count(self) -> int:
        return self._qmix_step_count

    def __repr__(self) -> str:
        return (
            f"QMIXSupervisor(zones={self.zone_names}, "
            f"n_agents={self.n_agents}, state_dim={self.state_dim}, "
            f"episodes={len(self.episode_buffer)}, "
            f"qmix_steps={self._qmix_step_count})"
        )
