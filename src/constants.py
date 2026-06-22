# src/constants.py
"""Константы проекта (RU+EN)"""

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Цветовая палитра для красивого дизайна
COLORS = {
    "pid": "#1f77b4",
    "mlp": "#ff7f0e",
    "adaptive": "#2ca02c",
    "rl": "#d62728",
    "trajectory": "#9467bd"
}

# Стандартные ограничения актуаторов USV
TAU_MAX = np.array([20.0, 10.0, 5.0])  # surge, sway, yaw