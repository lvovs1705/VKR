# src/controllers/pid_los.py
"""
ФИНАЛЬНАЯ ВЕРСИЯ PID + LOS — максимально стабильная.
"""

from src.controllers.base import BaseController
import numpy as np

class PIDLOSController(BaseController):
    def __init__(self,
                 kp: float = 0.4,
                 ki: float = 0.002,
                 kd: float = 3.0,
                 lookahead: float = 40.0,
                 desired_speed: float = 2.5):
        super().__init__("PID + LOS")
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lookahead = lookahead
        self.desired_speed = desired_speed

        self.integral = 0.0
        self.prev_error = 0.0

    def compute_control(self, eta: np.ndarray, nu: np.ndarray, ref) -> np.ndarray:
        pos = eta[:2]
        psi = eta[2]
        u = nu[0]

        path = ref.get_full_path(n_points=1500)
        distances = np.linalg.norm(path - pos, axis=1)
        idx = np.argmin(distances)

        lookahead_steps = int(self.lookahead / 0.3)
        lookahead_idx = min(idx + lookahead_steps, len(path) - 1)
        lookahead_point = path[lookahead_idx]

        error_vec = lookahead_point - pos
        desired_psi = np.arctan2(error_vec[1], error_vec[0])

        e_psi = desired_psi - psi
        e_psi = (e_psi + np.pi) % (2 * np.pi) - np.pi

        dt = 0.1
        self.integral += e_psi * dt
        self.integral = np.clip(self.integral, -5.0, 5.0)

        de_psi = (e_psi - self.prev_error) / dt
        tau_yaw = self.kp * e_psi + self.ki * self.integral + self.kd * de_psi

        e_speed = self.desired_speed - u
        tau_surge = 15.0 * e_speed + 6.0

        tau = np.array([tau_surge, 0.0, tau_yaw])
        tau = np.clip(tau, -20.0, 20.0)

        self.prev_error = e_psi

        dist_error = float(np.linalg.norm(error_vec))
        self.history["tau"].append(tau.copy())
        self.history["error"].append(dist_error)

        return tau