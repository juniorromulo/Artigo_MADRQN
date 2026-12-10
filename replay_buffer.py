"""
Replay buffer de sequências para a DRQN.

Guarda janelas de seq_len observações consecutivas.
"""

import random
import numpy as np
import torch
from collections import deque


class SequenceReplayBuffer:
    """
    Acumula observações do episódio e guarda transições em sequência.

    Cada item do buffer:
        state_seq:      (seq_len, obs_dim)
        action:         int
        reward:         float
        next_state_seq: (seq_len, obs_dim)
        done:           bool
    """

    def __init__(self, capacity, seq_len, device="cpu"):
        self.capacity = capacity
        self.seq_len = seq_len
        self.device = device
        self.buffer = deque(maxlen=capacity)
        self._obs_window = deque(maxlen=seq_len + 1)

    def reset_episode(self):
        """Limpa a janela no início de cada episódio."""
        self._obs_window.clear()

    def push(self, obs, action, reward, next_obs, done):
        """Adiciona uma transição. Só grava quando a janela está cheia."""
        if len(self._obs_window) == 0:
            self._obs_window.append(obs)

        self._obs_window.append(next_obs)

        if len(self._obs_window) >= self.seq_len + 1:
            window = list(self._obs_window)
            state_seq = np.array(window[-self.seq_len - 1 : -1], dtype=np.float32)
            next_state_seq = np.array(window[-self.seq_len :], dtype=np.float32)
            self.buffer.append((state_seq, action, reward, next_state_seq, done))

        if done:
            self._obs_window.clear()

    def sample(self, batch_size):
        """Amostra um batch e devolve tensores no device."""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=self.device),
            torch.tensor(actions, dtype=torch.long, device=self.device),
            torch.tensor(rewards, dtype=torch.float32, device=self.device),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device),
            torch.tensor(dones, dtype=torch.float32, device=self.device),
        )

    def __len__(self):
        return len(self.buffer)

    def __repr__(self):
        return f"SequenceReplayBuffer(size={len(self)}, capacity={self.capacity}, seq_len={self.seq_len})"
