"""
DRQN usada por cada agente.

Entrada -> FC + ReLU + Dropout -> LSTM -> Dropout -> FC -> valores-Q
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DRQN(nn.Module):
    """
    Deep Recurrent Q-Network.

    Args:
        obs_dim: tamanho do vetor de observação.
        hidden_dim: tamanho do estado oculto da LSTM.
        n_actions: número de ações (uma saída Q por ação).
        n_lstm_layers: camadas LSTM empilhadas.
        dropout: taxa de dropout (desligado em eval).
    """

    def __init__(self, obs_dim, hidden_dim, n_actions, n_lstm_layers=1, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_lstm_layers = n_lstm_layers

        self.fc_in = nn.Linear(obs_dim, hidden_dim)
        self.drop_in = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=dropout if n_lstm_layers > 1 else 0.0,
        )
        self.drop_lstm = nn.Dropout(dropout)

        self.fc_q = nn.Linear(hidden_dim, n_actions)

    def forward(self, x, hidden=None):
        """
        Args:
            x: (batch, seq_len, obs_dim)
            hidden: (h, c) da LSTM, ou None para começar do zero.

        Returns:
            q_values: (batch, seq_len, n_actions)
            hidden: (h, c) atualizado.
        """
        batch_size = x.size(0)

        if hidden is None:
            hidden = self.init_hidden(batch_size, x.device)

        x = self.drop_in(F.relu(self.fc_in(x)))
        x, hidden = self.lstm(x, hidden)
        q = self.fc_q(self.drop_lstm(x))

        return q, hidden

    def init_hidden(self, batch_size, device=None):
        """Estado oculto (h0, c0) zerado."""
        device = device or next(self.parameters()).device
        h0 = torch.zeros(self.n_lstm_layers, batch_size, self.hidden_dim, device=device)
        c0 = torch.zeros(self.n_lstm_layers, batch_size, self.hidden_dim, device=device)
        return (h0, c0)
