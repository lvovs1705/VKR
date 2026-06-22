# src/controllers/adaptive_controller.py
"""
Адаптивный нейроконтроллер: RBF сеть + LSTM + базовый PID.
Исправлено: размер входа = 8 (eta 3 + nu 3 + closest 2)
"""

import torch
import torch.nn as nn
from src.controllers.base import BaseController
import numpy as np

class AdaptiveController(BaseController):
    class RBF(nn.Module):
        def __init__(self, n_centers: int = 20, input_dim: int = 8):
            super().__init__()
            self.centers = nn.Parameter(torch.randn(n_centers, input_dim) * 0.1)
            self.sigma = nn.Parameter(torch.ones(n_centers) * 0.5)
            self.linear = nn.Linear(n_centers, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (batch, 8)
            dist = torch.cdist(x.unsqueeze(0), self.centers.unsqueeze(0)).squeeze(0)
            phi = torch.exp(-dist ** 2 / (2 * self.sigma ** 2 + 1e-8))
            return self.linear(phi)

    def __init__(self):
        super().__init__("RBF + LSTM Adaptive")
        self.rbf = self.RBF(input_dim=8)                    # ← исправлено
        self.lstm = nn.LSTM(input_size=8, hidden_size=32, num_layers=1, batch_first=True)  # ← исправлено
        self.lstm_fc = nn.Linear(32, 3)
        self.hidden = None

    def compute_control(self, eta: np.ndarray, nu: np.ndarray, ref) -> np.ndarray:
        """Вычисление управляющих сигналов"""
        closest, _ = ref.closest_point(eta[:2])
        state = np.concatenate([eta, nu, closest]).astype(np.float32)
        state_t = torch.tensor(state).unsqueeze(0)          # (1, 8)

        # RBF
        rbf_out = self.rbf(state_t)

        # LSTM (адаптивная часть)
        if self.hidden is None:
            self.hidden = (
                torch.zeros(1, 1, 32),
                torch.zeros(1, 1, 32)
            )
        lstm_out, self.hidden = self.lstm(state_t.unsqueeze(1), self.hidden)
        lstm_out = self.lstm_fc(lstm_out.squeeze(1))

        # Суммируем выходы
        tau = (rbf_out + lstm_out).squeeze().detach().numpy()
        return np.clip(tau, -20.0, 20.0)