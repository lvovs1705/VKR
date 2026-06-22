import yaml
import pandas as pd
from pathlib import Path
from src.constants import RESULTS_DIR

def load_config() -> dict:
    with open("config.yaml") as f:
        return yaml.safe_load(f)

def save_experiment(history: dict, name: str):
    df = pd.DataFrame(history)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)