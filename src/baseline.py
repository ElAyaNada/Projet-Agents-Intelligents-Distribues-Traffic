"""
Politique de référence (baseline) : feu à durée fixe.

Le feu bascule de façon périodique toutes les `cycle` étapes,
indépendamment de l'état des files d'attente.
"""

from src.intersection import PHASE_NS, PHASE_ORANGE, PHASE_EW


class FixedTimerBaseline:
    """
    Politique à durée fixe.

    Cycle : NS (green_duration pas) → ORANGE (1 pas) → EW (green_duration pas)
            → ORANGE (1 pas) → NS …

    Paramètres
    ----------
    green_duration : int
        Nombre de pas de temps pour chaque phase verte.
    """

    def __init__(self, green_duration=5):
        self.green_duration = green_duration
        self._step_in_cycle = 0
        # Séquence : [NS×green, ORANGE×1, EW×green, ORANGE×1]
        self._cycle_len = 2 * green_duration + 2

    def reset(self):
        self._step_in_cycle = 0

    def select_action(self, state):
        """
        Retourne l'action (0=maintenir, 1=changer) selon la position
        dans le cycle prédéfini.
        """
        t = self._step_in_cycle % self._cycle_len
        self._step_in_cycle += 1

        # Transitions : à la fin de chaque phase, on déclenche un changement
        transition_points = {
            self.green_duration,           # fin NS → ORANGE
            self.green_duration + 1,       # fin ORANGE → EW
            2 * self.green_duration + 1,   # fin EW → ORANGE
            2 * self.green_duration + 2 - 1,  # fin ORANGE → NS (dernier pas)
        }
        return 1 if t in transition_points else 0
