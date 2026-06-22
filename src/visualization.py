# src/visualization.py
"""
Визуализация результатов симуляции USV.
Анимация движения, графики ошибок и управляющих сигналов.
"""

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st
import numpy as np
from src.constants import COLORS
from src.reference_trajectory import ReferenceTrajectory   # ← ЭТО БЫЛО ОТСУТСТВУЮЩЕЕ ИМПОРТ

def plot_animation(history: dict, trajectory: ReferenceTrajectory):
    """Интерактивная анимация движения USV по траектории"""
    fig = go.Figure()

    # Полная траектория
    path = trajectory.get_full_path(n_points=500)
    fig.add_trace(go.Scatter(
        x=path[:, 0], y=path[:, 1],
        mode="lines",
        name="Заданная траектория",
        line=dict(color=COLORS["trajectory"], width=3, dash="dash")
    ))

    # Путь USV
    eta = np.array(history["eta"])
    fig.add_trace(go.Scatter(
        x=eta[:, 0], y=eta[:, 1],
        mode="markers+lines",
        name="USV (реальное движение)",
        marker=dict(size=10, color="red"),
        line=dict(color="red", width=2)
    ))

    fig.update_layout(
        title="Анимация движения USV",
        xaxis_title="X (м)",
        yaxis_title="Y (м)",
        height=500,
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_metrics(history: dict, controller_name: str):
    """Дополнительные графики: ошибка, управляющие сигналы, скорость"""
    t = history["t"]
    error = history["error"]
    tau = np.array(history["tau"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=error, name="Ошибка слежения (м)", line=dict(color="crimson")))
    fig.add_trace(go.Scatter(x=t, y=tau[:, 0], name="τ_surge", line=dict(color="royalblue")))
    fig.add_trace(go.Scatter(x=t, y=tau[:, 2], name="τ_yaw", line=dict(color="forestgreen")))
    fig.update_layout(
        title=f"Метрики контроллера — {controller_name}",
        xaxis_title="Время (с)",
        height=400,
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)