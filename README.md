# Projet IAD — Contrôle Intelligent de Feux de Signalisation (Partie 1)

Agent Q-Learning tabulé pour l'optimisation d'un carrefour à 4 branches.

## Structure du dépôt

```
traffic_project/
├── src/
│   ├── intersection.py   # Simulation du carrefour (environnement MDP)
│   ├── agent.py          # Agent Q-Learning from scratch
│   └── baseline.py       # Politique de référence (feu à durée fixe)
├── train.py              # Script d'entraînement
├── evaluate.py           # Script d'évaluation & comparaison
├── results/              # Modèles sauvegardés (.pkl)
├── figures/              # Courbes exportées (.png)
└── README.md
```

## Installation

```bash
pip install numpy matplotlib seaborn
```

## Exécution

### 1. Entraînement

```bash
python train.py
```

Lance l'entraînement sur 2 scénarios (équilibré et asymétrique),
sauvegarde les modèles dans `results/` et les figures dans `figures/`.

### 2. Évaluation

```bash
python evaluate.py
```

Compare l'agent Q-Learning avec la baseline (feu à durée fixe),
génère les histogrammes de récompense et courbes d'attente.

## Scénarios de trafic

| Scénario     | λ_N | λ_S | λ_E | λ_O |
|--------------|-----|-----|-----|-----|
| Équilibré    | 0.5 | 0.5 | 0.5 | 0.5 |
| Asymétrique  | 0.9 | 0.9 | 0.2 | 0.2 |

## Paramètres Q-Learning

| Paramètre | Valeur | Justification |
|---|---|---|
| α (alpha) | 0.10 | Convergence stable, suffisamment réactif |
| γ (gamma) | 0.95 | Horizon temporel long, valorise l'avenir |
| ε initial  | 1.00 | Exploration totale au départ |
| ε min      | 0.05 | Maintient 5 % d'exploration résiduelle |
| ε decay    | 0.995| Décroissance douce sur ~600 épisodes |

## Résultats attendus

- Réduction de l'attente moyenne de **15–30 %** vs baseline sur le scénario asymétrique
- Convergence de la récompense en ~400–600 épisodes
