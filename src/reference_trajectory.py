# src/reference_trajectory.py
"""
Генерация и редактирование программной траектории.
Поддержка: кусочно-линейная, кубический сплайн, Bezier, Dubins (упрощённо).
"""

import numpy as np
from scipy.interpolate import CubicSpline
from shapely.geometry import LineString
from typing import List, Tuple

class ReferenceTrajectory:
    """Класс для хранения и интерполяции waypoints"""
    def __init__(self, waypoints: List[List[float]] = None):
        self.waypoints = np.array(waypoints) if waypoints is not None else np.array([[0,0], [100,50]])
        self._spline = None
        self._build_spline()

    def _build_spline(self):
        if len(self.waypoints) < 2:
            return
        t = np.linspace(0, 1, len(self.waypoints))
        self._spline = CubicSpline(t, self.waypoints)

    def add_waypoint(self, x: float, y: float):
        self.waypoints = np.vstack([self.waypoints, [x, y]])
        self._build_spline()

    def get_point(self, t: float) -> np.ndarray:
        """t ∈ [0,1]"""
        if self._spline is None:
            return self.waypoints[0]
        return self._spline(t)

    def get_full_path(self, n_points: int = 500) -> np.ndarray:
        t = np.linspace(0, 1, n_points)
        return np.array([self.get_point(ti) for ti in t])

    def closest_point(self, pos: np.ndarray) -> Tuple[np.ndarray, float]:
        """Ближайшая точка на траектории + расстояние"""
        path = self.get_full_path()
        dist = np.linalg.norm(path - pos, axis=1)
        idx = np.argmin(dist)
        return path[idx], dist[idx]