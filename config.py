"""
Zonas, hiperparâmetros e constantes do MADRQN.

As zonas seguem a planta baixa do dataset CASAS atmo1.
"""

import torch

# =============================================================================
# Zonas
# =============================================================================

ZONES = {
    "private_a": [
        "BedroomAWindowA", "BedroomAWindowB", "BedroomABed",
        "BedroomAArea", "BedroomADoor", "BathroomAArea",
    ],
    "private_b": [
        "BedroomBWindowA", "BedroomBWindowB", "BedroomBWindow",
        "EntrywayBDoor", "EntrywayB",
    ],
    "office": [
        "OfficeAWindowAA", "OfficeAWindowAB", "OfficeADoor",
        "OfficeAChairA", "OfficeAArea", "OfficeAChairB",
        "OfficeAWindowBA", "OfficeAWindowBB",
    ],
    "social": [
        "LivingRoomAAreaA", "LivingRoomAAreaB", "LivingRoomBArea",
        "DiningRoomAArea", "DiningRoomAWindowAA", "DiningRoomAWindowAB",
        "DiningRoomAWindowBA", "DiningRoomAWindowBB",
    ],
    "service": [
        "KitchenARefrigerator", "KitchenAStove", "KitchenAArea",
        "KitchenADiningChair", "BathroomBArea", "UtilityArea",
    ],
    "transition": [
        "MainDoor", "MainEntryway", "EntrywayCDoorA", "EntrywayCDoorB",
        "EntrywayDDoor", "HallwayA", "HallwayB",
    ],
}

# Sensor -> zona
SENSOR_TO_ZONE = {}
for zone, sensors in ZONES.items():
    for s in sensors:
        SENSOR_TO_ZONE[s] = zone


# =============================================================================
# Hiperparâmetros
# =============================================================================

# DRQN
HIDDEN_DIM = 64
NUM_LSTM_LAYERS = 1
DROPOUT = 0.3

# Treinamento
LEARNING_RATE = 1e-3
GAMMA = 0.99
EPSILON_START = 0.6
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.98
NUM_EPOCHS = 50
BATCH_SIZE = 64
SEQ_LEN = 8

# Replay buffer (grande o bastante para guardar várias épocas)
BUFFER_CAPACITY = 500_000

# Rede-alvo: cópia a cada N passos
TARGET_UPDATE_FREQ = 1000

# Early stopping pela val_loss
PATIENCE = 5            # épocas sem melhora antes de parar
MIN_EPOCHS = 10         # só ativa o early stopping depois disso
MIN_DELTA = 0.001       # melhora mínima na val_loss

# Divisão por dias: 70% treino, 15% validação, 15% teste
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Supervisor
SUPERVISOR_TYPE = "vdn"       # "vdn", "qmix" ou "none" (agentes independentes)
SUP_LEARNING_RATE = 5e-5      # menor que o dos agentes
SUP_GRAD_CLIP = 0.5
SUP_UPDATE_FREQ = 5           # update do supervisor a cada N episódios
SUP_WARMUP_EPOCHS = 0         # épocas iniciais sem supervisor
MIXING_EMBED_DIM = 32         # só usado pelo QMIX

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
