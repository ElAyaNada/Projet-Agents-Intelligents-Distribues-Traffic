"""
Script d'entraînement de l'agent Q-Learning.

Usage :
    python train.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.intersection import Intersection
from src.agent import QLearningAgent

# ── Hyper-paramètres ──────────────────────────────────────────────────────────
N_EPISODES    = 1000
STEPS_PER_EP  = 200
ALPHA         = 0.1
GAMMA         = 0.95
EPS_START     = 1.0
EPS_MIN       = 0.05
EPS_DECAY     = 0.995

SCENARIOS = {
    "equilibre":   [0.5, 0.5, 0.5, 0.5],
    "asymetrique": [0.9, 0.9, 0.2, 0.2],
}

os.makedirs("results",  exist_ok=True)
os.makedirs("figures",  exist_ok=True)


def train_scenario(name, lambdas, seed=42):
    print(f"\n=== Entraînement — scénario : {name} ===")
    env   = Intersection(lambdas=lambdas, seed=seed)
    agent = QLearningAgent(alpha=ALPHA, gamma=GAMMA,
                           epsilon_start=EPS_START,
                           epsilon_min=EPS_MIN,
                           epsilon_decay=EPS_DECAY)

    for ep in range(N_EPISODES):
        state      = env.reset()
        ep_reward  = 0.0

        for _ in range(STEPS_PER_EP):
            action              = agent.select_action(state)
            next_state, reward, _ = env.step(action)
            agent.update(state, action, reward, next_state)
            state     = next_state
            ep_reward += reward

        agent.record_episode(ep_reward)
        agent.decay_epsilon()

        if (ep + 1) % 100 == 0:
            avg = np.mean(agent.episode_rewards[-100:])
            print(f"  Épisode {ep+1:4d} | Récompense moy. (100 ep) : {avg:8.1f}"
                  f" | ε = {agent.epsilon:.3f} | États visités : {len(agent.Q)}")

    agent.save(f"results/agent_{name}.pkl")
    print(f"  Modèle sauvegardé → results/agent_{name}.pkl")
    print(f"  Stats Q : {agent.q_table_stats()}")
    return agent


def plot_rewards(agents_dict):
    """Courbes de récompense cumulée lissée pour chaque scénario."""
    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(1, len(agents_dict), figsize=(14, 4), sharey=False)

    for ax, (name, agent) in zip(axes, agents_dict.items()):
        rewards = np.array(agent.episode_rewards)
        window  = 50
        smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
        ax.plot(rewards, alpha=0.25, color="steelblue", label="Brut")
        ax.plot(range(window-1, len(rewards)), smoothed,
                color="steelblue", lw=2, label=f"Moyenne {window} ep")
        ax.set_title(f"Scénario : {name}", fontsize=12)
        ax.set_xlabel("Épisode")
        ax.set_ylabel("Récompense cumulée")
        ax.legend()

    fig.suptitle("Convergence Q-Learning — Récompense par épisode", fontsize=13)
    fig.tight_layout()
    fig.savefig("figures/convergence_rewards.png", dpi=150)
    plt.close()
    print("  Figure sauvegardée → figures/convergence_rewards.png")


def plot_epsilon(agents_dict):
    """Courbe de décroissance de ε."""
    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, agent in agents_dict.items():
        ax.plot(agent.epsilon_history, label=name)
    ax.set_title("Décroissance de ε (exploration)")
    ax.set_xlabel("Épisode")
    ax.set_ylabel("ε")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/epsilon_decay.png", dpi=150)
    plt.close()
    print("  Figure sauvegardée → figures/epsilon_decay.png")


def plot_q_heatmap(agent, name):
    """
    Heatmap de la valeur max Q(s,*) pour les états les plus visités,
    en fixant la phase à NS (0) et en projetant sur 2 files (N, E).
    """
    sns.set_theme(style="white")
    Q_grid = np.full((11, 11), np.nan)

    for state, q_vals in agent.Q.items():
        q_n, q_s, q_e, q_w, phase = state
        if phase == 0:  # Phase NS uniquement
            Q_grid[q_n, q_e] = max(float(np.max(q_vals)),
                                   Q_grid[q_n, q_e] if not np.isnan(Q_grid[q_n, q_e]) else -np.inf)

    fig, ax = plt.subplots(figsize=(7, 6))
    mask = np.isnan(Q_grid)
    sns.heatmap(Q_grid, mask=mask, cmap="RdYlGn", ax=ax,
                xticklabels=range(11), yticklabels=range(11),
                cbar_kws={"label": "max Q(s,·)"})
    ax.set_xlabel("File Est (véhicules)")
    ax.set_ylabel("File Nord (véhicules)")
    ax.set_title(f"Heatmap Q — phase N/S — scénario {name}")
    fig.tight_layout()
    fig.savefig(f"figures/q_heatmap_{name}.png", dpi=150)
    plt.close()
    print(f"  Figure sauvegardée → figures/q_heatmap_{name}.png")


if __name__ == "__main__":
    trained = {}
    for name, lam in SCENARIOS.items():
        trained[name] = train_scenario(name, lam)

    print("\n=== Génération des figures ===")
    plot_rewards(trained)
    plot_epsilon(trained)
    for name, agent in trained.items():
        plot_q_heatmap(agent, name)

    print("\n✓ Entraînement terminé.")
