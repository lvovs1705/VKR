# src/controllers/base.py
from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any

class BaseController(ABC):
    """Абстрактный базовый контроллер (RU+EN)"""
    def __init__(self, name: str):
        self.name = name
        self.history = {"tau": [], "error": []}

    @abstractmethod
    def compute_control(self, eta: np.ndarray, nu: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Вычислить управляющие усилия τ = [Xu, Yv, Nr]"""
        pass

    def reset(self):
        self.history = {"tau": [], "error": []}

    def get_name(self) -> str:
        return self.name