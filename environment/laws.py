"""
Módulo de leis.

Restrições que as ações dos agentes precisam respeitar. Por enquanto só
existe uma: a ação tem que pertencer ao espaço de ações da zona. Restrições
de tempo (ex.: intervalo mínimo entre ligar e desligar uma luz) entrariam aqui.
"""

from typing import Dict, Optional, Tuple


class LawsModule:
    """Valida as ações de acordo com as leis do ambiente."""

    def __init__(self, zone_action_maps: Dict[str, dict]):
        self.zone_action_maps = zone_action_maps
        # {zona: {id: nome_da_ação}}
        self._id_to_name = {
            zone: {v: k for k, v in amap.items()}
            for zone, amap in zone_action_maps.items()
        }

    def validate_action(self, zone: str, action_id: int) -> Tuple[bool, Optional[str]]:
        """
        Returns:
            (válida, motivo). O motivo só vem preenchido quando a ação é inválida.
        """
        n_actions = len(self.zone_action_maps.get(zone, {}))
        if action_id < 0 or action_id >= n_actions:
            return False, f"Ação {action_id} fora do intervalo [0, {n_actions}) da zona '{zone}'"

        return True, None

    def __repr__(self) -> str:
        zones = ", ".join(
            f"{z}:{len(a)}" for z, a in self.zone_action_maps.items()
        )
        return f"LawsModule(zones=[{zones}])"
