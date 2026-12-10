"""
Modelo de ambiente do MADRQN.

Módulos:
    StateModule: estado de cada zona
    PerceptionModule: observações e recompensas
    DynamicsModule: avanço no tempo, timelines e transições
    InteractionModule: recebe as ações e registra as predições
    LawsModule: restrições sobre as ações
    CommunicationModule: canal supervisor -> agentes

HomeEnvironment junta os módulos e ZoneView é a visão local de cada agente.
"""

from .home_environment import HomeEnvironment, ZoneView
from .state import StateModule
from .perception import PerceptionModule
from .dynamics import DynamicsModule
from .interaction import InteractionModule
from .laws import LawsModule
from .communication import CommunicationModule

__all__ = [
    "HomeEnvironment",
    "ZoneView",
    "StateModule",
    "PerceptionModule",
    "DynamicsModule",
    "InteractionModule",
    "LawsModule",
    "CommunicationModule",
]
