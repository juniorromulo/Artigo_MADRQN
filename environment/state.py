"""
Módulo de estado.

O estado de cada zona é a observação mais recente dela (one-hot da última
ação + atributos de tempo). O estado global é a concatenação das zonas.
"""

import numpy as np
from typing import Dict, Optional


class StateModule:
    """Guarda o estado atual de cada zona da casa."""

    def __init__(self, zone_names: list[str]):
        self.zone_names = zone_names
        self._states: Dict[str, Optional[np.ndarray]] = {
            zone: None for zone in zone_names
        }
        self._last_updated_zone: Optional[str] = None

    def update(self, zone: str, observation: np.ndarray) -> None:
        self._states[zone] = observation.copy()
        self._last_updated_zone = zone

    def get(self, zone: str) -> Optional[np.ndarray]:
        """Estado da zona, ou None se ainda não houve evento nela."""
        return self._states.get(zone)

    def get_global(self) -> Optional[np.ndarray]:
        """Concatenação dos estados de todas as zonas, ou None se faltar alguma."""
        states = []
        for zone in self.zone_names:
            s = self._states[zone]
            if s is None:
                return None
            states.append(s)
        return np.concatenate(states)

    @property
    def last_updated_zone(self) -> Optional[str]:
        return self._last_updated_zone

    def reset(self) -> None:
        for zone in self.zone_names:
            self._states[zone] = None
        self._last_updated_zone = None

    def __repr__(self) -> str:
        active = sum(1 for s in self._states.values() if s is not None)
        return f"StateModule(zones={len(self.zone_names)}, active={active})"
