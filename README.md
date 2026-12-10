# MADRQN

Código dos experimentos do artigo "MADRQN: Uma Arquitetura Multiagente para Controle Residencial Baseada em Aprendizagem por Reforço" (SBESC 2026), com o dataset CASAS atmo1.

## Estrutura

```
MADRQN/
├── config.py              # zonas, hiperparâmetros e tipo de supervisor
├── preprocess.py          # CSV bruto do CASAS -> sequência de eventos
├── build_environment.py   # divide os dias e monta os ambientes
├── network.py             # DRQN (FC -> LSTM -> FC)
├── replay_buffer.py       # replay buffer de sequências
├── supervisor.py          # supervisor VDN
├── qmix_network.py        # rede de mistura do QMIX
├── qmix_supervisor.py     # supervisor QMIX
├── multi_train.py         # treinamento e avaliação
├── environment/
│   ├── home_environment.py  # HomeEnvironment e ZoneView
│   ├── state.py
│   ├── perception.py
│   ├── dynamics.py
│   ├── interaction.py
│   ├── laws.py
│   └── communication.py
├── atmo1.csv              # dados brutos (não versionado)
├── processed/             # saída do preprocess.py (não versionada)
├── multi_all_vdn_drqn.log
├── multi_all_qmix_drqn.log
└── madrqn_il_checkpoint.pt
```

## 1. Dados e pré-processamento

Os dados não estão no repositório. Baixe o dataset atmo1 do projeto CASAS (http://casas.wsu.edu/) e salve o arquivo bruto como `atmo1.csv` na raiz. Depois rode:

```bash
python preprocess.py ./atmo1.csv ./processed/atmo1
```

Gera `processed/atmo1_events.csv` (um evento por linha, com delta_t, hora e dia da semana em forma cíclica, zona e episódio) e `processed/atmo1_action_map.json`. Cada dia vira um episódio.

## Requisitos

Python 3.10 com PyTorch, NumPy e pandas. Os experimentos do artigo rodaram em GPU (CUDA); em CPU funciona, só que bem mais devagar.

## 2. Treinamento

A configuração é escolhida em `SUPERVISOR_TYPE`, no `config.py`:

| Configuração do artigo  | `SUPERVISOR_TYPE` |
|-------------------------|-------------------|
| Agentes independentes   | `"none"`          |
| MADRQN (VDN)            | `"vdn"`           |
| MADRQN (QMIX)           | `"qmix"`          |

```bash
python multi_train.py --data ./processed/atmo1_events.csv --action-map ./processed/atmo1_action_map.json
```

Para treinar só algumas zonas, use `--zones office social`.

Em segundo plano, como foram rodados os experimentos:

```bash
nohup python -u multi_train.py --data ./processed/atmo1_events.csv --action-map ./processed/atmo1_action_map.json > multi_all_vdn_drqn.log 2>&1 &
tail -f multi_all_vdn_drqn.log
```

Sem o `-u` a saída fica em buffer e o log pode demorar a aparecer.

## 3. Resultados

Os dias são divididos em ordem cronológica: 70% treino, 15% validação e 15% teste (186, 40 e 40 dias no atmo1). O early stopping acompanha a val_loss, e o modelo de menor val_loss é salvo em `madrqn_il_checkpoint.pt`. No final ele é carregado e avaliado no teste.

O nome do checkpoint é fixo, então duas execuções na mesma pasta sobrescrevem uma à outra. Para rodar configurações em paralelo, use pastas separadas.

Cada época do log mostra:

```
Epoch   4/50 | ε=0.553 | train_l=4.2658 | val_l=4.1812 | gap=-0.0845 (-2.0%) | sup[active]=19.4774 | acc=0.259
  office         : train_l=9.4968 val_l=7.1815 gap=-2.3153 acc=0.231
  ...
  → val_loss=4.1812 ★ (best=4.1812 @ep4, patience=0/5)
```

- `ε`: taxa de exploração, que decai a cada época
- `train_l` e `val_l`: perda TD em modo greedy no treino e na validação
- `gap`: val_l - train_l
- `sup[...]`: perda média do supervisor na época
- `acc`: acurácia no treino, com exploração
- `★`: melhor val_loss até ali (checkpoint salvo)

No fim vêm a tabela de overfitting (train_loss x val_loss por época) e as métricas no teste: acurácia, precisão, revocação e F1, nas versões macro e ponderada, globais e por zona.

Os dois logs incluídos são os das execuções usadas na Tabela III do artigo: VDN com acurácia de 65,30% e QMIX com 66,03%.

## Zonas

Definidas em `config.py`:

| Zona        | Sensores                              | Atributos |
|-------------|---------------------------------------|-----------|
| office      | OfficeA*                              | 8         |
| private_a   | BedroomA*, BathroomAArea              | 6         |
| private_b   | BedroomB*, EntrywayB*                 | 5         |
| service     | Kitchen*, BathroomBArea, UtilityArea  | 6         |
| social      | LivingRoom*, DiningRoom*              | 8         |
| transition  | MainDoor, Entryway*, Hallway*         | 7         |

## Hiperparâmetros

| Parâmetro            | Valor   | Descrição                                     |
|----------------------|---------|-----------------------------------------------|
| HIDDEN_DIM           | 64      | estado oculto da LSTM                         |
| NUM_LSTM_LAYERS      | 1       | camadas LSTM                                  |
| DROPOUT              | 0.3     | dropout antes e depois da LSTM                |
| LEARNING_RATE        | 1e-3    | Adam dos agentes                              |
| GAMMA                | 0.99    | fator de desconto                             |
| EPSILON_START / MIN  | 0.6 / 0.05 | exploração inicial e mínima                |
| EPSILON_DECAY        | 0.98    | decaimento do epsilon por época               |
| NUM_EPOCHS           | 50      | máximo de épocas                              |
| BATCH_SIZE           | 64      | batch da atualização local                    |
| SEQ_LEN              | 8       | tamanho da sequência no replay buffer         |
| BUFFER_CAPACITY      | 500.000 | capacidade do replay buffer                   |
| TARGET_UPDATE_FREQ   | 1000    | passos entre cópias para a rede-alvo          |
| PATIENCE / MIN_EPOCHS| 5 / 10  | early stopping                                |
| SUP_LEARNING_RATE    | 5e-5    | taxa de aprendizado do supervisor             |
| SUP_GRAD_CLIP        | 0.5     | clipping do gradiente do supervisor           |
| SUP_UPDATE_FREQ      | 5       | episódios entre updates do supervisor         |
| SUP_WARMUP_EPOCHS    | 0       | épocas iniciais sem supervisor                |
| MIXING_EMBED_DIM     | 32      | camada intermediária da mistura (QMIX)        |
