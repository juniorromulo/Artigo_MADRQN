"""
Rede de mistura (mixing network) do QMIX.

Combina os Q_i dos agentes em Q_tot de forma monotônica. Os pesos vêm de
hiper-redes condicionadas no estado global e passam por abs() para ficarem
não negativos; os biases não têm restrição.

Referência:
    Rashid et al. (2018), "QMIX: Monotonic Value Function Factorisation
    for Deep Multi-Agent Reinforcement Learning"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HyperNetwork(nn.Module):
    """Gera os pesos de uma camada da mistura a partir do estado global."""

    def __init__(self, state_dim: int, output_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class QMIXMixingNetwork(nn.Module):
    """
    Q_i (n_agents) -> camada 1 (n_agents -> embed_dim) -> ELU
                   -> camada 2 (embed_dim -> 1) + bias final -> Q_tot

    Args:
        n_agents: número de agentes (zonas).
        state_dim: tamanho do estado global.
        embed_dim: tamanho da camada intermediária.
        hyper_hidden_dim: tamanho da camada oculta das hiper-redes.
    """

    def __init__(self, n_agents: int, state_dim: int,
                 embed_dim: int = 32, hyper_hidden_dim: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim

        # Pesos (passam por abs no forward)
        self.hyper_w1 = HyperNetwork(state_dim, n_agents * embed_dim, hyper_hidden_dim)
        self.hyper_w2 = HyperNetwork(state_dim, embed_dim, hyper_hidden_dim)

        # Biases
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, q_values: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q_values: (batch, n_agents)
            state: (batch, state_dim)

        Returns:
            q_tot: (batch,)
        """
        batch_size = q_values.size(0)

        w1 = torch.abs(self.hyper_w1(state)).view(batch_size, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(batch_size, 1, self.embed_dim)

        w2 = torch.abs(self.hyper_w2(state)).view(batch_size, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(batch_size, 1, 1)

        q_in = q_values.unsqueeze(1)                    # (batch, 1, n_agents)
        hidden = F.elu(torch.bmm(q_in, w1) + b1)        # (batch, 1, embed_dim)

        q_tot = torch.bmm(hidden, w2) + b2              # (batch, 1, 1)

        return q_tot.squeeze(-1).squeeze(-1)
