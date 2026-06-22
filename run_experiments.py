# run_experiments.py
from src.simulator import USVSimulator
from src.controllers import *
import pandas as pd

def run_experiments():
    simulator = USVSimulator()
    controllers = [PIDLOSController(), MLPController(), AdaptiveController(), RLController()]
    results_table = []
    for ctrl in controllers:
        hist = simulator.run(ctrl, t_max=120)
        m = calculate_metrics(hist)
        results_table.append([ctrl.get_name(), m["RMSE"], m["Energy"]])
    df = pd.DataFrame(results_table, columns=["Controller", "RMSE", "Energy"])
    df.to_csv("results/comparison_table.csv", index=False)
    print(df)

if __name__ == "__main__":
    run_experiments()