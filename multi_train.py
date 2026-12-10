"""
Treinamento multiagente do MADRQN.

    1. Cria um agente DRQN por zona.
    2. Cria o supervisor (VDN, QMIX ou nenhum).
    3. Em cada episódio, os agentes agem com epsilon-greedy sobre as
       observações locais e atualizam suas DRQNs com o replay buffer local.
       O supervisor, se houver, atualiza as redes de tempos em tempos.
    4. Early stopping pela val_loss.
    5. As métricas (acurácia, F1 etc.) são calculadas no teste só no final,
       com o melhor modelo.

Uso:
    python multi_train.py --data processed/atmo1_events.csv \\
                          --action-map processed/atmo1_action_map.json
"""

import argparse
import random
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    BATCH_SIZE, BUFFER_CAPACITY, DEVICE, DROPOUT, EPSILON_DECAY,
    EPSILON_MIN, EPSILON_START, GAMMA, HIDDEN_DIM, LEARNING_RATE,
    MIN_EPOCHS, NUM_EPOCHS, NUM_LSTM_LAYERS, PATIENCE, SEQ_LEN,
    TARGET_UPDATE_FREQ, TRAIN_RATIO, VAL_RATIO, MIN_DELTA,
    SUPERVISOR_TYPE, SUP_LEARNING_RATE, SUP_GRAD_CLIP,
    SUP_UPDATE_FREQ, SUP_WARMUP_EPOCHS, MIXING_EMBED_DIM,
)
from build_environment import build_train_val_test_envs
from network import DRQN
from replay_buffer import SequenceReplayBuffer


# =============================================================================
# Seleção de ação
# =============================================================================

def select_action(net, obs, hidden, epsilon, n_actions, device):
    """Epsilon-greedy (treino)."""
    if random.random() < epsilon:
        action = random.randint(0, n_actions - 1)
        return action, hidden

    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    obs_t = obs_t.unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        q_values, hidden = net(obs_t, hidden)
    action = q_values[:, -1, :].argmax(dim=-1).item()
    return action, hidden


def select_action_greedy(net, obs, hidden, device):
    """Greedy (avaliação)."""
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    obs_t = obs_t.unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        q_values, hidden = net(obs_t, hidden)
    action = q_values[:, -1, :].argmax(dim=-1).item()
    return action, hidden


# =============================================================================
# Atualização local
# =============================================================================

def local_drqn_update(q_online, q_target, optimizer, buffer,
                      batch_size, gamma, device):
    """Um passo de atualização TD da DRQN de um agente."""
    if len(buffer) < batch_size:
        return None

    states, actions, rewards, next_states, dones = buffer.sample(batch_size)

    q_seq, _ = q_online(states)
    q_taken = q_seq[:, -1, :].gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        q_next_seq, _ = q_target(next_states)
        max_q_next = q_next_seq[:, -1, :].max(dim=-1).values

    target = rewards + gamma * max_q_next * (1 - dones)

    loss = F.mse_loss(q_taken, target)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_online.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()


# =============================================================================
# Perda em modo avaliação (greedy, sem backprop)
# =============================================================================

def compute_eval_loss(env, views, agent_networks, zone_names, gamma, device):
    """
    Perda TD (MSE) com política greedy, sem mexer nos pesos.

    Serve para a train_loss (comparada com a val_loss para ver overfitting)
    e para a val_loss (critério do early stopping).
    """
    for zone in zone_names:
        agent_networks[zone]["online"].eval()

    all_episodes = env.get_episodes()
    zone_losses = defaultdict(list)

    with torch.no_grad():
        for episode_id in all_episodes:
            env.reset(episode_id)

            hidden_states = {}
            for zone in zone_names:
                hidden_states[zone] = agent_networks[zone]["online"].init_hidden(1, device)

            for zone in zone_names:
                obs = views[zone].current_observation()
                if obs is None:
                    continue

                net_online = agent_networks[zone]["online"]
                net_target = agent_networks[zone]["target"]

                prev_obs = obs
                while not views[zone].done:
                    obs_t = torch.tensor(prev_obs, dtype=torch.float32, device=device)
                    obs_t = obs_t.unsqueeze(0).unsqueeze(0)
                    q_values, hidden_states[zone] = net_online(obs_t, hidden_states[zone])
                    action = q_values[0, 0, :].argmax().item()

                    next_obs, reward, done, info = views[zone].step(action)

                    q_taken = q_values[0, 0, action]

                    if next_obs is not None and not done:
                        next_obs_t = torch.tensor(next_obs, dtype=torch.float32, device=device)
                        next_obs_t = next_obs_t.unsqueeze(0).unsqueeze(0)
                        q_next, _ = net_target(next_obs_t, hidden_states[zone])
                        max_q_next = q_next[0, 0, :].max()
                        target = reward + gamma * max_q_next
                    else:
                        target = torch.tensor(reward, dtype=torch.float32, device=device)

                    step_loss = F.mse_loss(q_taken, target)
                    zone_losses[zone].append(step_loss.item())

                    if next_obs is not None:
                        prev_obs = next_obs

    for zone in zone_names:
        agent_networks[zone]["online"].train()

    per_zone = {}
    all_losses = []
    for zone in zone_names:
        losses = zone_losses[zone]
        per_zone[zone] = np.mean(losses) if losses else 0.0
        all_losses.extend(losses)

    return {"avg_loss": np.mean(all_losses) if all_losses else 0.0, "per_zone": per_zone}


# =============================================================================
# Métricas finais (acurácia, precisão, revocação, F1)
# =============================================================================

def evaluate_metrics(env, views, agent_networks, zone_names, device):
    """Avaliação greedy no conjunto de teste. Só roda no final do treino."""
    for zone in zone_names:
        agent_networks[zone]["online"].eval()

    all_episodes = env.get_episodes()
    zone_tp = defaultdict(Counter)
    zone_fp = defaultdict(Counter)
    zone_fn = defaultdict(Counter)
    zone_total = defaultdict(int)
    zone_correct = defaultdict(int)

    for episode_id in all_episodes:
        env.reset(episode_id)

        hidden_states = {}
        for zone in zone_names:
            hidden_states[zone] = agent_networks[zone]["online"].init_hidden(1, device)

        for zone in zone_names:
            obs = views[zone].current_observation()
            if obs is None:
                continue

            while not views[zone].done:
                action, hidden_states[zone] = select_action_greedy(
                    agent_networks[zone]["online"], obs, hidden_states[zone], device
                )
                next_obs, reward, done, info = views[zone].step(action)

                pred = info.get("predicted_action")
                true = info.get("true_action")
                correct = info.get("correct", False)

                zone_total[zone] += 1
                if correct:
                    zone_correct[zone] += 1
                if pred is not None and true is not None:
                    if correct:
                        zone_tp[zone][true] += 1
                    else:
                        zone_fp[zone][pred] += 1
                        zone_fn[zone][true] += 1

                if next_obs is not None:
                    obs = next_obs

    for zone in zone_names:
        agent_networks[zone]["online"].train()

    # Métricas por zona e globais. As macro são médias por classe; as
    # ponderadas usam o suporte de cada classe.
    per_zone = {}
    global_precisions, global_recalls, global_f1s = [], [], []
    global_wp, global_wr, global_wf1 = 0.0, 0.0, 0.0
    global_support = sum(zone_total.values())

    for zone in zone_names:
        zt = zone_total[zone]
        zc = zone_correct[zone]
        z_acc = zc / zt if zt > 0 else 0.0
        all_actions = set(zone_tp[zone]) | set(zone_fp[zone]) | set(zone_fn[zone])

        z_precs, z_recs, z_f1s = [], [], []
        z_wp, z_wr, z_wf1 = 0.0, 0.0, 0.0

        for act in all_actions:
            tp = zone_tp[zone][act]
            fp = zone_fp[zone][act]
            fn = zone_fn[zone][act]
            support = tp + fn
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            z_precs.append(prec)
            z_recs.append(rec)
            z_f1s.append(f1)
            w = support / zt if zt > 0 else 0.0
            z_wp += prec * w
            z_wr += rec * w
            z_wf1 += f1 * w

        per_zone[zone] = {
            "total": zt, "correct": zc, "accuracy": z_acc,
            "macro_precision": np.mean(z_precs) if z_precs else 0.0,
            "macro_recall": np.mean(z_recs) if z_recs else 0.0,
            "macro_f1": np.mean(z_f1s) if z_f1s else 0.0,
            "weighted_precision": z_wp, "weighted_recall": z_wr,
            "weighted_f1": z_wf1,
        }
        global_precisions.extend(z_precs)
        global_recalls.extend(z_recs)
        global_f1s.extend(z_f1s)
        zw = zt / global_support if global_support > 0 else 0.0
        global_wp += z_wp * zw
        global_wr += z_wr * zw
        global_wf1 += z_wf1 * zw

    total_correct = sum(zone_correct.values())
    total_total = sum(zone_total.values())

    return {
        "accuracy": total_correct / total_total if total_total > 0 else 0.0,
        "total": total_total, "correct": total_correct,
        "macro_precision": np.mean(global_precisions) if global_precisions else 0.0,
        "macro_recall": np.mean(global_recalls) if global_recalls else 0.0,
        "macro_f1": np.mean(global_f1s) if global_f1s else 0.0,
        "weighted_precision": global_wp, "weighted_recall": global_wr,
        "weighted_f1": global_wf1,
        "per_zone": per_zone,
    }


# =============================================================================
# Loop de treinamento
# =============================================================================

def train_multi_agent(train_env, val_env, test_env, zone_action_maps, device):
    """
    Treina os agentes com o supervisor definido em SUPERVISOR_TYPE.

    O melhor modelo é o de menor val_loss. No final, ele é carregado e
    avaliado no teste, e o log mostra a evolução de train_loss e val_loss.
    """
    zone_names = sorted(zone_action_maps.keys())

    agent_networks = {}
    agent_buffers = {}
    agent_optimizers = {}

    for zone in zone_names:
        obs_dim = train_env.get_obs_dim(zone)
        n_actions = train_env.get_n_actions(zone)

        q_online = DRQN(obs_dim, HIDDEN_DIM, n_actions, NUM_LSTM_LAYERS, DROPOUT).to(device)
        q_target = DRQN(obs_dim, HIDDEN_DIM, n_actions, NUM_LSTM_LAYERS, DROPOUT).to(device)
        agent_buffers[zone] = SequenceReplayBuffer(BUFFER_CAPACITY, SEQ_LEN, device)

        q_target.load_state_dict(q_online.state_dict())
        q_target.eval()

        agent_networks[zone] = {"online": q_online, "target": q_target}
        agent_optimizers[zone] = torch.optim.Adam(q_online.parameters(), lr=LEARNING_RATE)

    # Supervisor
    state_dim = sum(train_env.get_obs_dim(z) for z in zone_names)
    supervisor = None
    zone_obs_dims = {z: train_env.get_obs_dim(z) for z in zone_names}

    if SUPERVISOR_TYPE == "vdn":
        from supervisor import VDNSupervisor
        supervisor = VDNSupervisor(
            agent_networks=agent_networks,
            zone_names=zone_names,
            gamma=GAMMA,
            learning_rate=SUP_LEARNING_RATE,
            target_update_freq=TARGET_UPDATE_FREQ,
            grad_clip=SUP_GRAD_CLIP,
            device=device,
        )
        supervisor.sync_targets()
    elif SUPERVISOR_TYPE == "qmix":
        from qmix_supervisor import QMIXSupervisor
        supervisor = QMIXSupervisor(
            agent_networks=agent_networks,
            zone_names=zone_names,
            zone_obs_dims=zone_obs_dims,
            gamma=GAMMA,
            learning_rate=SUP_LEARNING_RATE,
            target_update_freq=TARGET_UPDATE_FREQ,
            grad_clip=SUP_GRAD_CLIP,
            embed_dim=MIXING_EMBED_DIM,
            device=device,
        )
        supervisor.sync_targets()

    train_views = train_env.get_zone_views()
    val_views = val_env.get_zone_views()
    test_views = test_env.get_zone_views()

    epsilon = EPSILON_START
    global_step = 0
    all_episodes = train_env.get_episodes()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "sup_loss": []}

    print(f"\n{'='*60}")
    print(f"  TREINAMENTO MULTI-AGENTE MADRQN")
    print(f"{'='*60}")
    print(f"  Zonas:    {zone_names}")
    for z in zone_names:
        print(f"    {z}: obs_dim={train_env.get_obs_dim(z)}, n_actions={train_env.get_n_actions(z)}")
    print(f"  State dim (global): {state_dim}")
    print(f"  Episódios: train={len(train_env.get_episodes())}, "
          f"val={len(val_env.get_episodes())}, "
          f"test={len(test_env.get_episodes())}")
    print(f"  Epochs:   {NUM_EPOCHS} (max)")
    print(f"  Early stop: patience={PATIENCE}, min_delta={MIN_DELTA}, min_epochs={MIN_EPOCHS}")
    print(f"  Device:   {device}")
    print(f"  Arquitetura: DRQN")
    print(f"  Supervisor: {SUPERVISOR_TYPE} | lr={SUP_LEARNING_RATE}, "
          f"grad_clip={SUP_GRAD_CLIP}, freq={SUP_UPDATE_FREQ}, "
          f"warmup={SUP_WARMUP_EPOCHS}"
          + (f", mix_dim={MIXING_EMBED_DIM}" if SUPERVISOR_TYPE == "qmix" else ""))
    print(f"{'='*60}\n")

    best_val_loss = float("inf")
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, NUM_EPOCHS + 1):
        ep_order = list(all_episodes)
        random.shuffle(ep_order)

        epoch_correct = defaultdict(int)
        epoch_total = defaultdict(int)
        epoch_losses = []
        sup_losses = []

        for ep_idx, episode_id in enumerate(ep_order):
            train_env.reset(episode_id)

            hidden_states = {}
            for zone in zone_names:
                hidden_states[zone] = agent_networks[zone]["online"].init_hidden(1, device)

            for zone in zone_names:
                agent_buffers[zone].reset_episode()

            obs_dict = {}
            active_zones = []
            for zone in zone_names:
                obs = train_views[zone].current_observation()
                if obs is not None:
                    obs_dict[zone] = obs
                    active_zones.append(zone)

            if not active_zones:
                continue

            episode_done = False
            while not episode_done:
                action_dict = {}
                for zone in active_zones:
                    if train_views[zone].done:
                        continue
                    obs = obs_dict.get(zone)
                    if obs is None:
                        continue

                    action, hidden_states[zone] = select_action(
                        agent_networks[zone]["online"], obs, hidden_states[zone],
                        epsilon, train_env.get_n_actions(zone), device
                    )
                    action_dict[zone] = action

                if not action_dict:
                    break

                next_obs_dict = {}
                rewards_dict = {}
                done_dict = {}
                for zone in list(action_dict.keys()):
                    next_obs, reward, done, info = train_views[zone].step(action_dict[zone])
                    next_obs_dict[zone] = next_obs
                    rewards_dict[zone] = reward
                    done_dict[zone] = done
                    epoch_total[zone] += 1
                    if info.get("correct", False):
                        epoch_correct[zone] += 1
                    if obs_dict.get(zone) is not None:
                        agent_buffers[zone].push(
                            obs_dict[zone], action_dict[zone], reward,
                            next_obs if next_obs is not None else np.zeros_like(obs_dict[zone]),
                            done,
                        )

                if supervisor is not None:
                    supervisor.store_step(obs_dict, action_dict, rewards_dict, next_obs_dict, done_dict)

                for zone in action_dict:
                    loss = local_drqn_update(
                        agent_networks[zone]["online"],
                        agent_networks[zone]["target"],
                        agent_optimizers[zone],
                        agent_buffers[zone],
                        BATCH_SIZE, GAMMA, device,
                    )
                    if loss is not None:
                        epoch_losses.append(loss)
                    global_step += 1
                    if global_step % TARGET_UPDATE_FREQ == 0:
                        agent_networks[zone]["target"].load_state_dict(
                            agent_networks[zone]["online"].state_dict()
                        )

                for zone in action_dict:
                    if next_obs_dict.get(zone) is not None:
                        obs_dict[zone] = next_obs_dict[zone]
                    else:
                        obs_dict.pop(zone, None)

                episode_done = all(train_views[z].done for z in active_zones)

            if supervisor is not None:
                supervisor.end_episode()

            if (supervisor is not None
                    and epoch > SUP_WARMUP_EPOCHS
                    and (ep_idx + 1) % SUP_UPDATE_FREQ == 0):
                sup_loss = supervisor.train_vdn(n_updates=1)
                if sup_loss is not None:
                    sup_losses.append(sup_loss)

        # Fim da época
        epsilon = max(epsilon * EPSILON_DECAY, EPSILON_MIN)

        total_correct = sum(epoch_correct.values())
        total_total = sum(epoch_total.values())
        train_acc = total_correct / total_total if total_total > 0 else 0.0
        avg_sup_loss = np.mean(sup_losses) if sup_losses else 0.0

        train_eval = compute_eval_loss(
            train_env, train_views, agent_networks, zone_names, GAMMA, device
        )
        val_eval = compute_eval_loss(
            val_env, val_views, agent_networks, zone_names, GAMMA, device
        )
        train_loss = train_eval["avg_loss"]
        val_loss = val_eval["avg_loss"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["sup_loss"].append(avg_sup_loss)

        gap = val_loss - train_loss
        gap_pct = (gap / train_loss * 100) if train_loss > 0 else 0.0

        sup_status = "off" if SUPERVISOR_TYPE == "none" else ("warmup" if epoch <= SUP_WARMUP_EPOCHS else "active")
        sup_str = f"{avg_sup_loss:.4f}" if sup_losses else "—"

        print(f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
              f"ε={epsilon:.3f} | "
              f"train_l={train_loss:.4f} | "
              f"val_l={val_loss:.4f} | "
              f"gap={gap:+.4f} ({gap_pct:+.1f}%) | "
              f"sup[{sup_status}]={sup_str} | "
              f"acc={train_acc:.3f}")
        for zone in zone_names:
            zt = epoch_total[zone]
            zc = epoch_correct[zone]
            za = zc / zt if zt > 0 else 0.0
            ztl = train_eval["per_zone"].get(zone, 0.0)
            zvl = val_eval["per_zone"].get(zone, 0.0)
            print(f"  {zone:15s}: train_l={ztl:.4f} val_l={zvl:.4f} "
                  f"gap={zvl-ztl:+.4f} acc={za:.3f}")

        # Early stopping
        is_best = ""
        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            is_best = " ★"
            save_checkpoint(agent_networks, zone_action_maps, zone_names, device)
        else:
            patience_counter += 1

        print(f"  → val_loss={val_loss:.4f}{is_best} "
              f"(best={best_val_loss:.4f} @ep{best_epoch}, "
              f"patience={patience_counter}/{PATIENCE})")

        if epoch >= MIN_EPOCHS and patience_counter >= PATIENCE:
            print(f"\nEarly stopping na epoch {epoch} "
                  f"(val_loss não melhorou por {PATIENCE} epochs)")
            break

    # -----------------------------------------------------------------
    # Overfitting: train_loss x val_loss por época
    # -----------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  ANÁLISE DE OVERFITTING")
    print(f"{'='*60}")
    print(f"  {'Epoch':>5s} {'train_loss':>11s} {'val_loss':>10s} "
          f"{'gap':>10s} {'gap%':>8s} {'sup_loss':>10s}")
    print(f"  {'-'*5} {'-'*11} {'-'*10} {'-'*10} {'-'*8} {'-'*10}")

    for i in range(len(history["train_loss"])):
        tl = history["train_loss"][i]
        vl = history["val_loss"][i]
        g = vl - tl
        gp = (g / tl * 100) if tl > 0 else 0.0
        vdn_l = history["sup_loss"][i]
        marker = " ★" if (i + 1) == best_epoch else ""
        print(f"  {i+1:5d} {tl:11.4f} {vl:10.4f} "
              f"{g:+10.4f} {gp:+7.1f}% {vdn_l:10.4f}{marker}")

    # Compara o gap médio do primeiro e do último terço do treino
    if len(history["train_loss"]) >= 3:
        gaps = [history["val_loss"][i] - history["train_loss"][i]
                for i in range(len(history["train_loss"]))]
        n3 = max(1, len(gaps) // 3)
        first_third = np.mean(gaps[:n3])
        last_third = np.mean(gaps[-n3:])
        gap_trend = last_third - first_third

        print(f"\n  Gap médio (início): {first_third:+.4f}")
        print(f"  Gap médio (final):  {last_third:+.4f}")
        print(f"  Tendência do gap:   {gap_trend:+.4f} ", end="")
        if gap_trend > 0.5:
            print("(overfitting: gap crescendo)")
        elif gap_trend < -0.1:
            print("(underfitting: gap diminuindo, pode treinar mais)")
        else:
            print("(estável)")

    # -----------------------------------------------------------------
    # Avaliação final no teste
    # -----------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"  AVALIAÇÃO FINAL NO TESTE (modelo da epoch {best_epoch})")
    print(f"{'='*60}")

    load_checkpoint(agent_networks, zone_names, device)

    test_metrics = evaluate_metrics(test_env, test_views, agent_networks, zone_names, device)

    print(f"  Accuracy:            {test_metrics['accuracy']:.4f}")
    print(f"  Macro Precision:     {test_metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:        {test_metrics['macro_recall']:.4f}")
    print(f"  Macro F1-Score:      {test_metrics['macro_f1']:.4f}")
    print(f"  Weighted Precision:  {test_metrics['weighted_precision']:.4f}")
    print(f"  Weighted Recall:     {test_metrics['weighted_recall']:.4f}")
    print(f"  Weighted F1-Score:   {test_metrics['weighted_f1']:.4f}")
    print(f"  Total steps:         {test_metrics['total']:,}")
    print()
    for zone in zone_names:
        zm = test_metrics["per_zone"].get(zone, {})
        print(f"  {zone:15s}: acc={zm.get('accuracy',0):.4f} "
              f"w_f1={zm.get('weighted_f1',0):.4f} "
              f"m_f1={zm.get('macro_f1',0):.4f} "
              f"({zm.get('correct',0):,}/{zm.get('total',0):,})")

    sup_steps = supervisor.vdn_step_count if supervisor is not None else 0
    print(f"\n  Supervisor ({SUPERVISOR_TYPE}) steps totais: {sup_steps}")
    print(f"{'='*60}")


# =============================================================================
# Checkpoint
# =============================================================================

def save_checkpoint(agent_networks, zone_action_maps, zone_names, device):
    checkpoint = {
        "zone_names": zone_names,
        "zone_action_maps": zone_action_maps,
        "agents": {zone: {"online_state_dict": agent_networks[zone]["online"].state_dict()}
                   for zone in zone_names},
    }
    torch.save(checkpoint, "madrqn_il_checkpoint.pt")


def load_checkpoint(agent_networks, zone_names, device):
    checkpoint = torch.load("madrqn_il_checkpoint.pt", map_location=device,
                            weights_only=False)
    for zone in zone_names:
        agent_networks[zone]["online"].load_state_dict(
            checkpoint["agents"][zone]["online_state_dict"]
        )


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Treinamento multiagente do MADRQN")
    parser.add_argument("--data", required=True, help="CSV de eventos pré-processados")
    parser.add_argument("--action-map", required=True, help="JSON com o mapa global de ações")
    parser.add_argument("--zones", nargs="*", default=None, help="Zonas a treinar (padrão: todas)")
    args = parser.parse_args()

    device = DEVICE
    print(f"Device: {device}")

    selected_zones = set(args.zones) if args.zones else None
    (train_env, val_env, test_env, zone_action_maps,
     train_eps, val_eps, test_eps) = build_train_val_test_envs(
        events_csv=args.data,
        action_map_json=args.action_map,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        selected_zones=selected_zones,
    )

    print(f"Train env: {train_env}")
    print(f"Val env:   {val_env}")
    print(f"Test env:  {test_env}")
    print(f"Episodes: train={len(train_eps)}, val={len(val_eps)}, test={len(test_eps)}")

    train_multi_agent(train_env, val_env, test_env, zone_action_maps, device)


if __name__ == "__main__":
    main()
