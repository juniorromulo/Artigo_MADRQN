"""
Módulo de interação.

Recebe a ação prevista por um agente, valida pelas leis e registra a
predição. No ambiente virtual, "executar" a ação é só compará-la com a
ação real do dataset.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from .laws import LawsModule


class InteractionModule:
    """Interface entre os agentes e o ambiente na hora de agir."""

    def __init__(self, zone_action_maps: Dict[str, dict],
                 laws: Optional[LawsModule] = None):
        self.zone_action_maps = zone_action_maps
        self.laws = laws or LawsModule(zone_action_maps)

        # (zona, ação prevista, ação real, acertou)
        self._prediction_log: List[Tuple[str, int, int, bool]] = []

    def submit_action(self, zone: str, predicted_action: int,
                      true_action: int) -> Tuple[int, float, bool]:
        """
        Registra a ação prevista e compara com a real.

        Ação que viola alguma lei conta como erro (recompensa -1).

        Returns:
            (ação executada, recompensa, acertou)
        """
        is_valid, reason = self.laws.validate_action(zone, predicted_action)

        if not is_valid:
            final_action = predicted_action
            correct = False
            reward = -1.0
        else:
            final_action = predicted_action
            correct = (predicted_action == true_action)
            reward = 1.0 if correct else -1.0

        self._prediction_log.append((zone, predicted_action, true_action, correct))

        return final_action, reward, correct

    def get_metrics(self, zone: Optional[str] = None) -> dict:
        """Total, acertos e acurácia das predições registradas (opcionalmente por zona)."""
        log = self._prediction_log
        if zone is not None:
            log = [(z, p, t, c) for z, p, t, c in log if z == zone]

        if not log:
            return {"total": 0, "correct": 0, "accuracy": 0.0}

        total = len(log)
        correct = sum(1 for _, _, _, c in log if c)

        return {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total > 0 else 0.0,
        }

    def reset_log(self) -> None:
        self._prediction_log = []

    @property
    def prediction_log(self) -> List[Tuple[str, int, int, bool]]:
        return self._prediction_log.copy()

    def __repr__(self) -> str:
        metrics = self.get_metrics()
        return (
            f"InteractionModule(predictions={metrics['total']}, "
            f"accuracy={metrics['accuracy']:.2%})"
        )
