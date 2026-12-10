"""
Módulo de comunicação.

Leva mensagens do supervisor para os agentes durante o treinamento.
Na execução os agentes atuam sozinhos e o canal fica desligado.
"""

import numpy as np
from typing import Dict, List, Optional


class CommunicationModule:
    """
    Canal entre o supervisor e os agentes.

    Cada agente tem uma caixa de entrada; o supervisor deposita as
    mensagens e o agente as consome.
    """

    def __init__(self, zone_names: list[str]):
        self.zone_names = zone_names
        self._inboxes: Dict[str, List[np.ndarray]] = {
            zone: [] for zone in zone_names
        }
        self._enabled = True

    def send(self, from_id: str, to_zone: str, message: np.ndarray) -> bool:
        """
        Envia uma mensagem para o agente de uma zona.

        Returns:
            False se o canal estiver desligado ou a zona não existir.
        """
        if not self._enabled:
            return False

        if to_zone not in self._inboxes:
            return False

        self._inboxes[to_zone].append(message.copy())
        return True

    def broadcast(self, from_id: str, message: np.ndarray) -> int:
        """Envia a mesma mensagem para todos. Retorna quantos receberam."""
        count = 0
        for zone in self.zone_names:
            if self.send(from_id, zone, message):
                count += 1
        return count

    def receive(self, zone: str) -> Optional[np.ndarray]:
        """Retira a mensagem mais antiga da caixa, ou None se estiver vazia."""
        if not self._inboxes.get(zone):
            return None
        return self._inboxes[zone].pop(0)

    def receive_all(self, zone: str) -> List[np.ndarray]:
        """Retira todas as mensagens pendentes."""
        messages = self._inboxes.get(zone, []).copy()
        self._inboxes[zone] = []
        return messages

    def has_messages(self, zone: str) -> bool:
        return len(self._inboxes.get(zone, [])) > 0

    def enable(self) -> None:
        """Liga o canal (treinamento)."""
        self._enabled = True

    def disable(self) -> None:
        """Desliga o canal (execução) e descarta o que estava pendente."""
        self._enabled = False
        for zone in self.zone_names:
            self._inboxes[zone] = []

    def reset(self) -> None:
        """Esvazia as caixas no início de um episódio."""
        for zone in self.zone_names:
            self._inboxes[zone] = []

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def __repr__(self) -> str:
        pending = sum(len(msgs) for msgs in self._inboxes.values())
        status = "ON" if self._enabled else "OFF"
        return f"CommunicationModule(status={status}, pending={pending})"
