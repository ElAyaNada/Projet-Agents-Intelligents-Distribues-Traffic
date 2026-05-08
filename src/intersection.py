"""
Module de simulation du carrefour à 4 branches.
Gère les files d'attente, les arrivées stochastiques (Poisson),
et l'écoulement du trafic selon la phase active du feu.
"""

import numpy as np


# ── Constantes de phases ──────────────────────────────────────────────────────
PHASE_NS     = 0   # Nord-Sud autorisé à passer
PHASE_ORANGE = 1   # Transition (personne ne passe)
PHASE_EW     = 2   # Est-Ouest autorisé à passer

PHASE_NAMES = {PHASE_NS: "N/S", PHASE_ORANGE: "ORANGE", PHASE_EW: "E/O"}

# Branches : 0=Nord, 1=Sud, 2=Est, 3=Ouest
NORTH, SOUTH, EAST, WEST = 0, 1, 2, 3

# Branches qui s'écoulent selon la phase active
FLOWS = {
    PHASE_NS:     [NORTH, SOUTH],
    PHASE_ORANGE: [],
    PHASE_EW:     [EAST, WEST],
}

MAX_QUEUE   = 10   # Capacité max discrétisée par file (0..10)
MAX_FLOW    = 2    # Véhicules max qui partent par pas de temps (par branche active)


class Intersection:
    """
    Simulation d'un carrefour à 4 branches.

    Paramètres
    ----------
    lambdas : list[float]
        Taux d'arrivée Poisson pour [Nord, Sud, Est, Ouest].
    max_queue : int
        Capacité maximale d'une file (discrétisation des états).
    max_flow : int
        Débit maximal sortant par branche active par pas de temps.
    seed : int | None
        Graine aléatoire pour reproductibilité.
    """

    def __init__(self, lambdas=(0.5, 0.5, 0.5, 0.5),
                 max_queue=MAX_QUEUE, max_flow=MAX_FLOW, seed=None):
        self.lambdas   = np.array(lambdas, dtype=float)
        self.max_queue = max_queue
        self.max_flow  = max_flow
        self.rng       = np.random.default_rng(seed)
        self.reset()

    # ── API publique ──────────────────────────────────────────────────────────

    def reset(self):
        """Réinitialise le carrefour (files vides, phase N/S)."""
        self.queues = np.zeros(4, dtype=int)
        self.phase  = PHASE_NS
        return self._get_state()

    def step(self, action):
        """
        Applique une action et avance d'un pas de temps.

        action : int
            0 = Maintenir la phase courante
            1 = Changer de phase (avec passage par ORANGE si nécessaire)

        Retourne
        --------
        next_state : tuple
        reward     : float
        info       : dict
        """
        # 1. Transition de phase
        self.phase = self._next_phase(action)

        # 2. Écoulement : les véhicules partent selon la phase active
        departed = 0
        for branch in FLOWS[self.phase]:
            flow = min(self.queues[branch], self.max_flow)
            self.queues[branch] -= flow
            departed += flow

        # 3. Arrivées stochastiques (Poisson)
        arrivals = self.rng.poisson(self.lambdas)
        self.queues = np.minimum(self.queues + arrivals, self.max_queue)

        # 4. Récompense : négatif du total en attente, bonus départ
        total_waiting = int(self.queues.sum())
        reward = -total_waiting + 0.5 * departed

        return self._get_state(), reward, {
            "queues":       self.queues.copy(),
            "phase":        self.phase,
            "departed":     departed,
            "total_waiting": total_waiting,
        }

    def _next_phase(self, action):
        """
        Calcule la prochaine phase selon l'action choisie.
        action=0 → maintien ; action=1 → changement (NS↔EW via ORANGE)
        """
        if action == 0:
            return self.phase

        # Diagramme de transition : NS → ORANGE → EW → ORANGE → NS → …
        transitions = {
            PHASE_NS:     PHASE_ORANGE,
            PHASE_ORANGE: PHASE_EW if self.phase == PHASE_NS else PHASE_NS,
            PHASE_EW:     PHASE_ORANGE,
        }
        # On résout l'ambiguïté de ORANGE grâce à la phase précédente mémorisée
        if self.phase == PHASE_ORANGE:
            # on utilise le champ _prev_phase
            next_p = PHASE_EW if getattr(self, "_prev_phase", PHASE_NS) == PHASE_NS else PHASE_NS
        else:
            next_p = transitions[self.phase]

        self._prev_phase = self.phase
        return next_p

    def _get_state(self):
        """Retourne l'état courant sous forme de tuple hashable."""
        # Files discrétisées + phase courante
        return tuple(self.queues.tolist()) + (self.phase,)

    # ── Propriétés utilitaires ────────────────────────────────────────────────

    @property
    def state(self):
        return self._get_state()

    def state_size(self):
        """Nombre total d'états (pour info)."""
        return (self.max_queue + 1) ** 4 * 3
