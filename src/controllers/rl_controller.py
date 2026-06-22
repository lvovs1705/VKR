# src/controllers/rl_controller.py
"""
Deep RL контроллер на базе PPO (Stable-Baselines3).
Исправлено: защита от NaN + fallback на безопасное управление.
"""

from src.controllers.base import BaseController
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
import gymnasium as gym
import numpy as np
from src.constants import MODELS_DIR
import torch

class USVGymEnv(gym.Env):
    """Минимальное Gym-окружение для USV (dummy для обучения PPO)"""
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-20, high=20, shape=(3,), dtype=np.float32)
        self.usv = None
        self.ref = None

    def reset(self, seed=None, options=None):
        return np.zeros(8, dtype=np.float32), {}

    def step(self, action):
        obs = np.zeros(8, dtype=np.float32)
        reward = -np.linalg.norm(action) * 0.01
        done = False
        truncated = False
        return obs, reward, done, truncated, {}


class RLController(BaseController):
    def __init__(self):
        super().__init__("PPO RL")
        self.model_path = MODELS_DIR / "ppo.zip"

        if self.model_path.exists():
            try:
                self.model = PPO.load(self.model_path, device="cpu")
                print("✅ Загружена обученная PPO модель")
            except Exception as e:
                print(f"⚠️ Ошибка загрузки PPO: {e} → создаём новую")
                self._train_model()
        else:
            print("ℹ️ PPO модель не найдена → выполняем быстрое обучение...")
            self._train_model()

    def _train_model(self):
        """Быстрое обучение на dummy env (достаточно для демо)"""
        env = make_vec_env(lambda: USVGymEnv(), n_envs=1)
        self.model = PPO("MlpPolicy", env, verbose=0, device="cpu", learning_rate=0.0003)
        self.model.learn(total_timesteps=15000)   # уменьшено, чтобы не висло долго
        self.model.save(self.model_path)
        print("✅ PPO модель обучена и сохранена")

    def compute_control(self, eta: np.ndarray, nu: np.ndarray, ref) -> np.ndarray:
        """Безопасное вычисление управления с защитой от NaN"""
        closest, _ = ref.closest_point(eta[:2])
        obs = np.concatenate([eta, nu, closest]).astype(np.float32)

        try:
            action, _ = self.model.predict(obs, deterministic=True)
            action = action.flatten()

            # Защита от NaN (самое важное исправление)
            if np.any(np.isnan(action)) or np.any(np.isinf(action)):
                print("⚠️ PPO выдал NaN → fallback на безопасное управление")
                action = np.array([2.0, 0.0, 0.0])  # небольшой ход вперёд + нулевой поворот

        except Exception as e:
            print(f"⚠️ Ошибка PPO predict: {e} → fallback")
            action = np.array([2.0, 0.0, 0.0])

        return np.clip(action, -20.0, 20.0)