## f1-predictor

Outil d'aide à la décision pour détecter des marchés mal pricés sur Polymarket et Kalshi pour les événements de Formule 1 (vainqueur de course, pole position, podium).

### Structure du projet

- `data/` : chargement et cache des données FastF1.
- `markets/` : clients API pour Polymarket et Kalshi.
- `model/` : construction des features, calcul de probabilités et calibration.
- `signals/` : détection des signaux de value bet.
- `dashboard/` : application Streamlit pour visualiser les signaux.

### Installation

Dans le dossier `f1_predictor` :

```bash
poetry install
poetry shell
```

