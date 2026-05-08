"""
Script d'évaluation : comparaison Q-Learning vs Baseline à durée fixe.

Usage :
    python evaluate.py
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
from src.baseline import FixedTimerBaseline

N_EVAL_EPISODES = 200
STEPS_PER_EP    = 200

SCENARIOS = {
    "equilibre":   [0.5, 0.5, 0.5, 0.5],
    "asymetrique": [0.9, 0.9, 0.2, 0.2],
}

os.makedirs("figures", exist_ok=True)


def run_agent(env, agent, n_ep, steps):
    rewards, waitings = [], []
    for _ in range(n_ep):
        state, ep_r, ep_w = env.reset(), 0.0, 0
        for _ in range(steps):
            action = agent.select_action(state, greedy=True)
            state, r, info = env.step(action)
            ep_r += r
            ep_w += info["total_waiting"]
        rewards.append(ep_r)
        waitings.append(ep_w / steps)   # attente moyenne par pas
    return np.array(rewards), np.array(waitings)


def run_baseline(env, baseline, n_ep, steps):
    rewards, waitings = [], []
    for _ in range(n_ep):
        state, ep_r, ep_w = env.reset(), 0.0, 0
        baseline.reset()
        for _ in range(steps):
            action = baseline.select_action(state)
            state, r, info = env.step(action)
            ep_r += r
            ep_w += info["total_waiting"]
        rewards.append(ep_r)
        waitings.append(ep_w / steps)
    return np.array(rewards), np.array(waitings)


def evaluate_scenario(name, lambdas, seed=0):
    print(f"\n=== Évaluation — scénario : {name} ===")

    # Chargement de l'agent entraîné
    agent = QLearningAgent()
    agent.load(f"results/agent_{name}.pkl")

    env      = Intersection(lambdas=lambdas, seed=seed)
    baseline = FixedTimerBaseline(green_duration=5)

    ql_r, ql_w   = run_agent(env, agent, N_EVAL_EPISODES, STEPS_PER_EP)
    env          = Intersection(lambdas=lambdas, seed=seed)
    bl_r, bl_w   = run_baseline(env, baseline, N_EVAL_EPISODES, STEPS_PER_EP)

    print(f"  Q-Learning  | Récompense: {ql_r.mean():.1f} ± {ql_r.std():.1f}"
          f" | Attente moy/pas: {ql_w.mean():.2f}")
    print(f"  Baseline    | Récompense: {bl_r.mean():.1f} ± {bl_r.std():.1f}"
          f" | Attente moy/pas: {bl_w.mean():.2f}")

    gain = (bl_w.mean() - ql_w.mean()) / bl_w.mean() * 100
    print(f"  Réduction attente Q-Learning vs Baseline : {gain:.1f}%")

    return {
        "ql_rewards": ql_r, "bl_rewards": bl_r,
        "ql_waiting": ql_w, "bl_waiting": bl_w,
        "gain": gain,
    }


def plot_comparison(results):
    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    labels   = list(results.keys())
    colors   = {"Q-Learning": "#2196F3", "Baseline": "#FF7043"}

    for col, name in enumerate(labels):
        data = results[name]

        # Récompense
        ax = axes[0, col]
        ax.hist(data["ql_rewards"], bins=30, alpha=0.7,
                color=colors["Q-Learning"], label="Q-Learning")
        ax.hist(data["bl_rewards"], bins=30, alpha=0.7,
                color=colors["Baseline"],  label="Baseline")
        ax.set_title(f"Distribution récompenses — {name}", fontsize=11)
        ax.set_xlabel("Récompense / épisode")
        ax.set_ylabel("Fréquence")
        ax.legend()

        # Attente par épisode (évolution)
        ax = axes[1, col]
        ax.plot(data["ql_waiting"], alpha=0.6,
                color=colors["Q-Learning"], label="Q-Learning")
        ax.plot(data["bl_waiting"], alpha=0.6,
                color=colors["Baseline"],  label="Baseline")
        # Moyennes
        ax.axhline(data["ql_waiting"].mean(), color=colors["Q-Learning"],
                   lw=2, ls="--", label=f"Moy. QL={data['ql_waiting'].mean():.2f}")
        ax.axhline(data["bl_waiting"].mean(), color=colors["Baseline"],
                   lw=2, ls="--", label=f"Moy. BL={data['bl_waiting'].mean():.2f}")
        ax.set_title(f"Attente moyenne par pas — {name}", fontsize=11)
        ax.set_xlabel("Épisode")
        ax.set_ylabel("Véhicules en attente (moy.)")
        ax.legend(fontsize=8)

    fig.suptitle("Comparaison Q-Learning vs Baseline (feu à durée fixe)", fontsize=13)
    fig.tight_layout()
    fig.savefig("figures/comparison.png", dpi=150)
    plt.close()
    print("\n  Figure sauvegardée → figures/comparison.png")


def plot_alpha_sensitivity():
    """Analyse de sensibilité à α (taux d'apprentissage)."""
    from src.agent import QLearningAgent

    sns.set_theme(style="darkgrid")
    alphas  = [0.01, 0.05, 0.1, 0.3, 0.5]
    N_EP    = 500
    STEPS   = 100
    lambdas = [0.5, 0.5, 0.5, 0.5]

    fig, ax = plt.subplots(figsize=(9, 5))
    window  = 30

    for alpha in alphas:
        env   = Intersection(lambdas=lambdas, seed=1)
        agent = QLearningAgent(alpha=alpha, gamma=0.95,
                               epsilon_start=1.0, epsilon_min=0.05,
                               epsilon_decay=0.99)
        for ep in range(N_EP):
            state    = env.reset()
            ep_r     = 0.0
            for _ in range(STEPS):
                act             = agent.select_action(state)
                ns, r, _        = env.step(act)
                agent.update(state, act, r, ns)
                state = ns
                ep_r += r
            agent.record_episode(ep_r)
            agent.decay_epsilon()

        rewards  = np.array(agent.episode_rewards)
        smoothed = np.convolve(rewards, np.ones(window)/window, mode="valid")
        ax.plot(range(window-1, N_EP), smoothed, label=f"α={alpha}")

    ax.set_title("Sensibilité au taux d'apprentissage α", fontsize=12)
    ax.set_xlabel("Épisode")
    ax.set_ylabel("Récompense lissée")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/alpha_sensitivity.png", dpi=150)
    plt.close()
    print("  Figure sauvegardée → figures/alpha_sensitivity.png")


if __name__ == "__main__":
    results = {}
    for name, lam in SCENARIOS.items():
        results[name] = evaluate_scenario(name, lam)

    plot_comparison(results)
    print("\n=== Analyse de sensibilité à α ===")
    plot_alpha_sensitivity()
    print("\n✓ Évaluation terminée.")
