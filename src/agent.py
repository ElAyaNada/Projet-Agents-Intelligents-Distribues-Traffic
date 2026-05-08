"""
Module agent Q-Learning tabulé — implémentation from scratch.

Algorithme : Q-Learning (off-policy TD)
Politique   : ε-greedy avec décroissance exponentielle
"""

import numpy as np
import pickle


class QLearningAgent:
    """
    Agent Q-Learning pour le contrôle d'un feu de signalisation.

    Paramètres
    ----------
    n_actions : int
        Nombre d'actions disponibles (2 : maintenir / changer).
    alpha : float
        Taux d'apprentissage (0 < α ≤ 1).
    gamma : float
        Facteur d'actualisation (0 < γ ≤ 1).
    epsilon_start : float
        Valeur initiale de ε pour l'exploration.
    epsilon_min : float
        Valeur plancher de ε.
    epsilon_decay : float
        Facteur de décroissance de ε par épisode.
    """

    def __init__(self, n_actions=2,
                 alpha=0.1, gamma=0.95,
                 epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.n_actions     = n_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon_start
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Table Q sous forme de dictionnaire {état: array[n_actions]}
        self.Q = {}

        # Statistiques
        self.episode_rewards  = []
        self.epsilon_history  = []
        self.steps_total      = 0

    # ── API principale ────────────────────────────────────────────────────────

    def select_action(self, state, greedy=False):
        """
        Choisit une action selon la politique ε-greedy.

        greedy=True → politique gloutonne pure (évaluation).
        """
        if not greedy and self.rng_explore() < self.epsilon:
            return np.random.randint(self.n_actions)   # Exploration
        return int(np.argmax(self._q(state)))           # Exploitation

    def update(self, state, action, reward, next_state):
        """
        Met à jour la table Q via la règle de Q-Learning :

            Q(s,a) ← Q(s,a) + α [ r + γ·max_a' Q(s',a') − Q(s,a) ]
        """
        q_current  = self._q(state)[action]
        q_next_max = np.max(self._q(next_state))

        td_target = reward + self.gamma * q_next_max
        td_error  = td_target - q_current

        self.Q[state][action] += self.alpha * td_error
        self.steps_total += 1

    def decay_epsilon(self):
        """Décroissance de ε après chaque épisode."""
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)
        self.epsilon_history.append(self.epsilon)

    def record_episode(self, total_reward):
        self.episode_rewards.append(total_reward)

    # ── Persistance ──────────────────────────────────────────────────────────

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"Q": self.Q,
                         "epsilon": self.epsilon,
                         "episode_rewards": self.episode_rewards}, f)

    def load(self, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.Q               = data["Q"]
        self.epsilon         = data["epsilon"]
        self.episode_rewards = data["episode_rewards"]

    # ── Utilitaires ───────────────────────────────────────────────────────────

    def _q(self, state):
        """Retourne ou initialise le vecteur Q pour un état donné."""
        if state not in self.Q:
            self.Q[state] = np.zeros(self.n_actions)
        return self.Q[state]

    @staticmethod
    def rng_explore():
        return np.random.random()

    def q_table_stats(self):
        """Statistiques succinctes sur la table Q."""
        if not self.Q:
            return {}
        all_vals = np.concatenate(list(self.Q.values()))
        return {
            "n_states_visited": len(self.Q),
            "q_mean":  float(np.mean(all_vals)),
            "q_std":   float(np.std(all_vals)),
            "q_min":   float(np.min(all_vals)),
            "q_max":   float(np.max(all_vals)),
        }
