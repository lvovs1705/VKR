# src/simulator.py
"""
Симулятор USV с Runge-Kutta 4 интеграцией, шумами и возмущениями.
"""
import numpy as np
from src.usv_dynamics import USV
from src.reference_trajectory import ReferenceTrajectory
from typing import Dict, List, Tuple

class USVSimulator:
    def __init__(self, dt: float = 0.1):
        self.dt = dt
        self.usv = USV()
        self.trajectory = ReferenceTrajectory()
        self.history: Dict[str, List] = {"t": [], "eta": [], "nu": [], "tau": [], "error": []}

    def run(self, controller, t_max: float = 120.0) -> Dict:
        self.usv.reset()
        self.history = {"t": [], "eta": [], "nu": [], "tau": [], "error": []}
        t = 0.0
        while t < t_max:
            eta, nu = self.usv.eta, self.usv.nu
            tau = controller.compute_control(eta, nu, self.trajectory)

            # RK4 integration
            k1 = self._derivative(eta, nu, tau)
            k2 = self._derivative(eta + 0.5*self.dt*k1[:3], nu + 0.5*self.dt*k1[3:], tau)
            k3 = self._derivative(eta + 0.5*self.dt*k2[:3], nu + 0.5*self.dt*k2[3:], tau)
            k4 = self._derivative(eta + self.dt*k3[:3], nu + self.dt*k3[3:], tau)

            state = np.concatenate([eta, nu])
            state += (self.dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)

            self.usv.eta = state[:3]
            self.usv.nu = state[3:]
            # === ЗАЩИТА ОТ ЧИСЛОВОГО ВЗРЫВА ===
            self.usv.nu = np.clip(self.usv.nu, -5.0, 5.0)  # ограничиваем скорость
            self.usv.eta[2] = (self.usv.eta[2] + np.pi) % (2 * np.pi) - np.pi  # нормализация угла
            # Возмущения
            self.usv.tau_dist = np.array([0.5*np.sin(t), 0.3*np.cos(t*0.7), 0.2*np.sin(t*1.3)])

            error = np.linalg.norm(self.trajectory.closest_point(self.usv.eta[:2])[0] - self.usv.eta[:2])

            self.history["t"].append(t)
            self.history["eta"].append(self.usv.eta.copy())
            self.history["nu"].append(self.usv.nu.copy())
            self.history["tau"].append(tau.copy())
            self.history["error"].append(error)

            t += self.dt
        return self.history

    def _derivative(self, eta: np.ndarray, nu: np.ndarray, tau: np.ndarray) -> np.ndarray:
        # Вспомогательная функция для RK4
        u, v, r = nu
        psi = eta[2]
        R = np.array([[np.cos(psi), -np.sin(psi), 0],
                      [np.sin(psi),  np.cos(psi), 0],
                      [0,0,1]])
        M = self.usv.M
        C = np.array([[0,0,-self.usv.m*v],[0,0,self.usv.m*u],[self.usv.m*v,-self.usv.m*u,0]])
        D = self.usv.D
        nu_dot = np.linalg.inv(M) @ (tau + self.usv.tau_dist - C@nu - D@nu)
        eta_dot = R @ nu
        return np.concatenate([eta_dot, nu_dot])