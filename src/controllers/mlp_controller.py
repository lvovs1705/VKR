# src/controllers/mlp_controller.py
"""
ПРОСТАЯ И СТАБИЛЬНАЯ ВЕРСИЯ MLP Direct БЕЗ ОБУЧЕНИЯ.
Первые 50 шагов — максимальный рывок вперёд (должно убрать петлю).
"""

import torch
import torch.nn as nn
from src.controllers.base import BaseController
import numpy as np
from pathlib import Path
from src.constants import MODELS_DIR

class MLPController(BaseController):
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(8, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 3)
            )

        def forward(self, x):
            return self.net(x)

    def __init__(self):
        super().__init__("MLP Direct")
        self.model = self.MLP()
        self.model_path = MODELS_DIR / "mlp.pth"
        self.step_counter = 0

        if self.model_path.exists() and self.model_path.stat().st_size > 0:
            try:
                self.model.load_state_dict(torch.load(self.model_path, map_location="cpu", weights_only=True))
                print("✅ Загружена стабильная MLP модель")
            except Exception:
                print("⚠️ Используем свежие веса")

    def compute_control(self, eta: np.ndarray, nu: np.ndarray, ref) -> np.ndarray:
        self.step_counter += 1

        # === ЖЁСТКИЙ RUSH: первые 50 шагов — чистый рывок вперёд ===
        if self.step_counter <= 100:
            tau = np.array([30.0, 0.0, 0.0])   # максимально сильная тяга вперёд
            return tau

        # После 50 шага — MLP
        closest, _ = ref.closest_point(eta[:2])
        state = np.concatenate([eta, nu, closest])
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            tau = self.model(state_t).squeeze().numpy()

        return np.clip(tau, -20.0, 20.0)

    def save_model(self):
        torch.save(self.model.state_dict(), self.model_path)
        print("💾 MLP модель сохранена")

    def reset_model(self):
        self.model = self.MLP()
        self.step_counter = 0
        if self.model_path.exists():
            self.model_path.unlink()
        print("🔄 MLP модель сброшена")