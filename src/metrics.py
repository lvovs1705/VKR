# src/metrics.py
"""
Расчёт сравнительных метрик для контроллеров USV.
С защитой от пустых/неполных историй.
"""

import numpy as np

def calculate_metrics(history: dict) -> dict:
    """Вычисляет RMSE, максимальную ошибку, энергию и Success с защитой."""
    error = np.array(history.get("error", []))
    tau = np.array(history.get("tau", []))

    if len(error) == 0:
        return {
            "RMSE": float("nan"),
            "Max_error": float("nan"),
            "Energy": float("nan"),
            "Success": False
        }

    # Защита от NaN внутри массива
    error = error[np.isfinite(error)]
    if len(error) == 0:
        return {
            "RMSE": float("nan"),
            "Max_error": float("nan"),
            "Energy": float("nan"),
            "Success": False
        }

    rmse = float(np.sqrt(np.mean(error**2)))
    max_err = float(np.max(error))
    energy = float(np.sum(np.abs(tau)) * 0.1) if len(tau) > 0 else float("nan")

    # Критерий успеха (последние 50 шагов ≈ последние 5 секунд)
    success = bool(np.mean(error[-50:]) < 2.0) if len(error) >= 50 else False

    return {
        "RMSE": rmse,
        "Max_error": max_err,
        "Energy": energy,
        "Success": success
    }