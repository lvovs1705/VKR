# src/usv_dynamics.py
"""
Математическая модель беспилотного надводного аппарата (USV)
3-DOF динамика по Fossen (1994) + Norrbin модель для yaw.
Класс USV с методом step(control_inputs, dt).
"""

import numpy as np
from typing import Tuple, Optional
from src.constants import TAU_MAX

class USV:
    """
    3-DOF USV модель (surge, sway, yaw).
    Уравнения:
        M ν̇ + C(ν)ν + D(ν)ν = τ + τ_wind + τ_current
    """
    def __init__(self, m: float = 23.0, Iz: float = 1.5):
        self.m = m
        self.Iz = Iz

        # Массово-инерционная матрица (включая added mass)
        self.M = np.diag([m + 2.0, m + 10.0, Iz + 1.0])

        # Линейные коэффициенты демпфирования
        self.D = np.diag([-0.5, -10.0, -1.0])

        # Состояние
        self.eta = np.zeros(3)   # [x, y, ψ]
        self.nu = np.zeros(3)    # [u, v, r]

        # Возмущения (будут обновляться в simulator)
        self.tau_dist = np.zeros(3)

    def step(self, tau: np.ndarray, dt: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """Один шаг динамики с ограничением управления"""
        tau = np.clip(tau, -TAU_MAX, TAU_MAX)

        # Coriolis + centripetal
        u, v, r = self.nu
        C = np.array([[0, 0, -self.m*v],
                      [0, 0, self.m*u],
                      [self.m*v, -self.m*u, 0]])

        # Полное уравнение
        M_inv = np.linalg.inv(self.M)
        nu_dot = M_inv @ (tau + self.tau_dist - C @ self.nu - self.D @ self.nu)

        # Интеграция (RK4 будет в simulator)
        self.nu += nu_dot * dt
        # Кинематика
        psi = self.eta[2]
        R = np.array([[np.cos(psi), -np.sin(psi), 0],
                      [np.sin(psi),  np.cos(psi), 0],
                      [0, 0, 1]])
        self.eta += (R @ np.array([self.nu[0], self.nu[1], self.nu[2]])) * dt

        return self.eta.copy(), self.nu.copy()

    def reset(self, x: float = 0.0, y: float = 0.0, psi: float = 0.0):
        self.eta = np.array([x, y, psi])
        self.nu = np.zeros(3)
        self.tau_dist = np.zeros(3)