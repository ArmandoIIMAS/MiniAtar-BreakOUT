# DDQN para MinAtar Breakout
#
# pip install minatar gymnasium torch matplotlib tqdm
#
# Con esta configuración, a los 10M frames el agente promedia unos 35 puntos
# (100 partidas con epsilon 0.01). Jugando al azar se sacan ~0.4.

import json
import math
import os
import random

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from minatar.gym import register_envs
from tqdm import tqdm

# PASO 1. Registrar MinAtar y fijar semillas

# con gymnasium 1.x los juegos de MinAtar hay que registrarlos a mano
if "MinAtar/Breakout-v1" not in gym.registry:
    register_envs()

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


# --- hiperparámetros ---
# a un lado dejo lo que usa el paper de MinAtar, por si quiero comparar

ENV_ID = "MinAtar/Breakout-v1"

# PASO 2. Hiperparámetros 
GAMMA = 0.9             # paper: 0.99
BATCH_SIZE = 64         # paper: 32
BUFFER_SIZE = 100_000
REPLAY_START = 64       # paper: 5000

LR = 5e-5               # AdamW; el paper usa RMSprop con 2.5e-4
WEIGHT_DECAY = 1e-4

# epsilon baja exponencial: ~37% a los 250k frames, ~2% al millón
EPS_START = 1.0
EPS_END = 0.001
EPS_DECAY_FRAMES = 250_000

TAU = 0.005                 # actualización suave de la red objetivo
TARGET_UPDATE_PERIOD = 6    # cada cuántos frames se hace

TOTAL_FRAMES = 10_000_000
MAX_STEPS_EPISODE = 10_000  # por si una partida se alarga demasiado

EVAL_EVERY = 100_000        # evalúa y guarda checkpoint cada 100k frames
EVAL_EPISODES = 30
EVAL_EPSILON = 0.01
LOG_EVERY = 10_000          # cada cuánto se actualiza la barra de tqdm

CHECKPOINT_DIR = "checkpoints_original"
RESUME = True               # si ya existe last.pt, sigue desde ahí

# frames en los que guardo una copia de la red para el video de la progresión
SNAPSHOT_FRAMES = [
    0, 25_000, 50_000, 100_000, 200_000, 300_000, 500_000, 750_000,
    1_000_000, 1_500_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000,
    6_000_000, 8_000_000, 10_000_000,
]

# PASO 3. Red neuronal
# --- red ---
# dos convoluciones 3x3 y una capa densa de 512; el estado es de 10x10x4

class SimpleCNN(nn.Module):
    def __init__(self, state_shape, n_actions):
        super().__init__()
        h, w, c = state_shape
        self.network = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, stride=1, padding="same"),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding="same"),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * h * w, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        # MinAtar da (batch, 10, 10, 4) y Conv2d quiere los canales primero
        x = x.permute(0, 3, 1, 2)
        return self.network(x)

# PASO 4. Replay buffer
# --- replay buffer ---
# los estados se guardan como bool para que 100k transiciones no ocupen tanta RAM

class ReplayBuffer:
    def __init__(self, capacity, state_shape):
        self.capacity = capacity
        self.states = np.zeros((capacity, *state_shape), dtype=np.bool_)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.bool_)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminals = np.zeros(capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def push(self, state, action, reward, next_state, terminal):
        self.states[self.idx] = state
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.next_states[self.idx] = next_state
        self.terminals[self.idx] = terminal
        self.idx = (self.idx + 1) % self.capacity  # ya lleno, sobrescribe lo más viejo
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ids = np.random.randint(0, self.size, size=batch_size)
        states = torch.as_tensor(self.states[ids], dtype=torch.float32, device=device)
        actions = torch.as_tensor(self.actions[ids], device=device).unsqueeze(1)
        rewards = torch.as_tensor(self.rewards[ids], device=device).unsqueeze(1)
        next_states = torch.as_tensor(self.next_states[ids], dtype=torch.float32, device=device)
        terminals = torch.as_tensor(self.terminals[ids], device=device).unsqueeze(1)
        return states, actions, rewards, next_states, terminals

    def __len__(self):
        return self.size

# PASO 5. Agente DDQN
# --- agente ---

class DDQNAgent:
    def __init__(self, state_shape, n_actions):
        self.n_actions = n_actions
        self.policy_net = SimpleCNN(state_shape, n_actions).to(device)
        self.target_net = SimpleCNN(state_shape, n_actions).to(device)

        # las dos redes arrancan con los mismos pesos
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(
            self.policy_net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY,
        )
        # lo del paper sería:
        # self.optimizer = torch.optim.RMSprop(
        #     self.policy_net.parameters(), lr=2.5e-4, alpha=0.95, eps=0.01, centered=True,
        # )
        self.loss_fn = nn.SmoothL1Loss()  # Huber
        self.memory = ReplayBuffer(BUFFER_SIZE, state_shape)
        self.frame = 0

    def epsilon(self):
        # probabilidad de moverse al azar; baja exponencial con los frames
        # en el paper es lineal: de 1.0 a 0.1 en los primeros 100k frames
        return EPS_END + (EPS_START - EPS_END) * math.exp(-self.frame / EPS_DECAY_FRAMES)

    def select_action(self, state, epsilon):
        # epsilon-greedy:
        #   con probabilidad epsilon      -> acción al azar (explora)
        #   con probabilidad 1 - epsilon  -> argmax_a Q(s, a), la de mayor Q
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return self.policy_net(state_t).argmax(dim=1).item()

    def learn(self):
        s, a, r, s_next, terminal = self.memory.sample(BATCH_SIZE)

        # Double DQN: la red de política escoge la siguiente acción
        # y la red objetivo dice cuánto vale
        with torch.no_grad():
            next_actions = self.policy_net(s_next).argmax(dim=1, keepdim=True)
            q_next = self.target_net(s_next).gather(1, next_actions)
            q_target = r + GAMMA * q_next * (1.0 - terminal)  # si perdió, no hay futuro

        q_expected = self.policy_net(s).gather(1, a)
        loss = self.loss_fn(q_expected, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

    def soft_update(self):
        # target = tau * policy + (1 - tau) * target
        with torch.no_grad():
            for t, p in zip(self.target_net.parameters(), self.policy_net.parameters()):
                t.mul_(1.0 - TAU).add_(p, alpha=TAU)

# PASO 6. Checkpoints
# --- checkpoints ---
# last.pt es para reanudar; el replay buffer no se guarda, se vuelve a llenar solo

def save_checkpoint(agent, history, path):
    torch.save({
        "policy": agent.policy_net.state_dict(),
        "target": agent.target_net.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "frame": agent.frame,
        "history": history,
    }, path)


def load_checkpoint(agent, path):
    ckpt = torch.load(path, map_location=device)
    agent.policy_net.load_state_dict(ckpt["policy"])
    agent.target_net.load_state_dict(ckpt["target"])
    agent.optimizer.load_state_dict(ckpt["optimizer"])
    agent.frame = ckpt["frame"]
    return ckpt["history"]


def save_snapshot(agent, n_episodes):
    # solo la red de política, y en info.json cuántas partidas llevaba
    snap_dir = os.path.join(CHECKPOINT_DIR, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    torch.save(agent.policy_net.state_dict(),
               os.path.join(snap_dir, f"policy_{agent.frame:09d}.pth"))

    info_path = os.path.join(snap_dir, "info.json")
    info = {}
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
    info[str(agent.frame)] = {"frames": agent.frame, "partidas": n_episodes}
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

# PASO 7. Evaluación
# --- evaluación ---

def evaluate(agent, n_episodes, epsilon, seed=None, render=False):
    # render=True abre una ventana (MinAtar dibuja solo dentro de step), no sirve en Colab
    env = gym.make(ENV_ID, render_mode="human" if render else None)
    scores = []
    for ep in range(n_episodes):
        # semilla solo en el primer reset, si no todas las partidas salen iguales
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        total = 0.0
        for _ in range(MAX_STEPS_EPISODE):
            action = agent.select_action(obs, epsilon)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        scores.append(total)
    env.close()
    return scores

# PASO 8. Entrenamiento por frames
# --- entrenamiento ---

def train():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    last_path = os.path.join(CHECKPOINT_DIR, "last.pt")
    best_path = os.path.join(CHECKPOINT_DIR, "best_policy.pth")

    env = gym.make(ENV_ID)
    state_shape = env.observation_space.shape
    n_actions = env.action_space.n
    agent = DDQNAgent(state_shape, n_actions)

    history = {
        "episode_rewards": [],
        "eval_frames": [],
        "eval_means": [],
        "best_eval": float("-inf"),
    }
    if RESUME and os.path.exists(last_path):
        history = load_checkpoint(agent, last_path)
        print(f"Reanudando desde el frame {agent.frame:,}")

    snapshot_frames = set(SNAPSHOT_FRAMES)
    if agent.frame == 0 and 0 in snapshot_frames:
        save_snapshot(agent, 0)  # la red sin entrenar

    obs, _ = env.reset(seed=SEED + agent.frame)
    episode_reward = 0.0
    episode_steps = 0

    pbar = tqdm(total=TOTAL_FRAMES, initial=agent.frame, desc="Entrenando")
    while agent.frame < TOTAL_FRAMES:
        # a) elige movimiento: al azar con probabilidad epsilon, si no el de mayor Q
        action = agent.select_action(obs, agent.epsilon())

        # b) juega un paso
        next_obs, reward, terminated, truncated, _ = env.step(action)
        agent.frame += 1
        episode_steps += 1
        episode_reward += float(reward)

        # c) guarda el recuerdo en la memoria
        # va terminated y no truncated: si la partida se corta por tiempo, el futuro sí cuenta
        agent.memory.push(obs, action, reward, next_obs, terminated)
        obs = next_obs

        # d) aprende de 64 recuerdos al azar (desde que la memoria tiene al menos 64)
        if len(agent.memory) >= REPLAY_START:
            agent.learn()
            # e) cada 6 pasos acerca un poco la red objetivo
            if agent.frame % TARGET_UPDATE_PERIOD == 0:
                agent.soft_update()

        # f) si perdió, reinicia la partida
        if terminated or truncated or episode_steps >= MAX_STEPS_EPISODE:
            history["episode_rewards"].append(episode_reward)
            obs, _ = env.reset()
            episode_reward = 0.0
            episode_steps = 0

        # copia de la red para el video, solo en los frames de SNAPSHOT_FRAMES
        if agent.frame in snapshot_frames:
            save_snapshot(agent, len(history["episode_rewards"]))

        if agent.frame % LOG_EVERY == 0:
            last100 = history["episode_rewards"][-100:]
            pbar.set_postfix(
                eps=f"{agent.epsilon():.3f}",
                media100=f"{np.mean(last100):.2f}" if last100 else "-",
                mejor_eval=f"{history['best_eval']:.2f}" if history["eval_means"] else "-",
            )

        # g) cada 100k frames presenta examen y guarda todo
        if agent.frame % EVAL_EVERY == 0:
            scores = evaluate(agent, EVAL_EPISODES, EVAL_EPSILON, seed=SEED + 1)
            mean_score = float(np.mean(scores))
            history["eval_frames"].append(agent.frame)
            history["eval_means"].append(mean_score)
            if mean_score > history["best_eval"]:
                history["best_eval"] = mean_score
                torch.save(agent.policy_net.state_dict(), best_path)
            save_checkpoint(agent, history, last_path)
            tqdm.write(f"Frame {agent.frame:,}: evaluación media {mean_score:.2f} "
                       f"(mejor {history['best_eval']:.2f})")

        pbar.update(1)

    pbar.close()
    env.close()
    save_checkpoint(agent, history, last_path)
    torch.save(agent.policy_net.state_dict(), os.path.join(CHECKPOINT_DIR, "final_policy.pth"))
    return agent, history

# PASO 9. Gráficas con media móvil
# --- gráficas ---

def moving_average(x, window=100):
    x = np.asarray(x, dtype=np.float32)
    if len(x) < window:
        return np.array([])
    return np.convolve(x, np.ones(window) / window, mode="valid")


def plot_history(history, path=None, window=100):
    rewards = history["episode_rewards"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(rewards, alpha=0.25, label="Por episodio")
    ma = moving_average(rewards, window)
    if len(ma):
        axes[0].plot(range(window - 1, len(rewards)), ma, label=f"Media móvil ({window})")
    axes[0].set_xlabel("Episodio")
    axes[0].set_ylabel("Recompensa")
    axes[0].set_title("Entrenamiento (con exploración)")
    axes[0].legend()

    axes[1].plot(history["eval_frames"], history["eval_means"], marker="o")
    axes[1].set_xlabel("Frames")
    axes[1].set_ylabel("Recompensa media")
    axes[1].set_title(f"Evaluación (epsilon={EVAL_EPSILON})")

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    plt.show()


# --- main ---

def load_policy(path):
    env = gym.make(ENV_ID)
    agent = DDQNAgent(env.observation_space.shape, env.action_space.n)
    env.close()
    agent.policy_net.load_state_dict(torch.load(path, map_location=device))
    agent.policy_net.eval()
    return agent


if __name__ == "__main__":
    agent, history = train()
    plot_history(history, os.path.join(CHECKPOINT_DIR, "curvas.png"))

    # al final pruebo el mejor modelo en 30 partidas con otra semilla
    best_agent = load_policy(os.path.join(CHECKPOINT_DIR, "best_policy.pth"))
    scores = evaluate(best_agent, 30, EVAL_EPSILON, seed=123)
    print(f"Mejor modelo en 30 partidas: media {np.mean(scores):.2f}, "
          f"desviación {np.std(scores):.2f}, máximo {max(scores):.0f}")