# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time
from src.usv_dynamics import USV
from src.reference_trajectory import ReferenceTrajectory
from src.simulator import USVSimulator
from src.controllers import *
from src.utils import load_config, save_experiment
from src.metrics import calculate_metrics
from src.visualization import plot_animation
from src.constants import COLORS

st.set_page_config(page_title="USV Neural Control", layout="wide", page_icon="🚢")
st.title("🚢 Анализ нейросетевых алгоритмов управления USV")
st.markdown("**Дипломная работа** — Реал-тайм симуляция и сравнение 4 контроллеров")

config = load_config()

# Sidebar — настройки
with st.sidebar:
    st.header("Параметры траектории")
    waypoints_input = st.text_input("Waypoints (x1,y1;x2,y2;...)", "0,0;50,20;100,0;150,40;200,10")
    waypoints = [list(map(float, p.split(","))) for p in waypoints_input.split(";")]
    trajectory = ReferenceTrajectory(waypoints)

    # ←←← НОВЫЕ СЛАЙДЕРЫ PID (только один блок!) ←←←
    st.header("Настройка PID + LOS (real-time)")
    kp = st.slider("kp (пропорциональный)", 0.1, 2.0, 0.4, 0.01)
    ki = st.slider("ki (интегральный)", 0.0, 0.05, 0.002, 0.001)
    kd = st.slider("kd (дифференциальный)", 0.5, 5.0, 3.0, 0.1)
    lookahead = st.slider("Lookahead расстояние (м)", 10.0, 60.0, 40.0, 1.0)
    desired_speed = st.slider("Желаемая скорость (м/с)", 1.0, 4.0, 2.5, 0.1)
    # online_learning = st.checkbox("Включить онлайн-обучение MLP", value=True)
    st.header("Контроллеры")
    controllers_list = ["PID + LOS", "MLP Direct", "RBF + LSTM Adaptive", "PPO RL"]
    selected = st.multiselect("Выберите контроллеры для сравнения",
                              controllers_list,
                              default=["PID + LOS", "MLP Direct"])

    st.header("Симуляция")
    t_max = st.slider("Время симуляции (с)", 30, 300, 120)
    dt = st.slider("Шаг интегрирования dt", 0.05, 0.5, 0.1)
    st.header("Управление MLP")
    if st.button("🔄 Сбросить MLP модель"):
        temp = MLPController()
        temp.reset_model()
        st.success("Модель MLP сброшена!")
        st.rerun()

# Главный дашборд
tab1, tab2, tab3 = st.tabs(["Настройка и запуск", "Результаты одной симуляции", "Сравнение контроллеров"])

with tab1:
    st.subheader("Интерактивная траектория")
    col1, col2 = st.columns([3, 1])
    with col1:
        fig_traj = go.Figure()
        path = trajectory.get_full_path()
        fig_traj.add_trace(go.Scatter(x=path[:, 0], y=path[:, 1], mode="lines+markers", name="Траектория"))
        st.plotly_chart(fig_traj, use_container_width=True)

    # ====================== ОБЫЧНЫЙ ЗАПУСК ======================
    if st.button("🚀 Запустить симуляцию", type="primary"):
        simulator = USVSimulator(dt=dt)
        results = {}
        progress_bar = st.progress(0)

        for i, ctrl_name in enumerate(selected):
            if ctrl_name == "PID + LOS":
                ctrl = PIDLOSController(kp=kp, ki=ki, kd=kd, lookahead=lookahead, desired_speed=desired_speed)
            elif ctrl_name == "MLP Direct":
                ctrl = MLPController()
            elif ctrl_name == "RBF + LSTM Adaptive":
                ctrl = AdaptiveController()
            elif ctrl_name == "PPO RL":
                ctrl = RLController()

            history = simulator.run(ctrl, t_max=t_max)
            results[ctrl_name] = history
            save_experiment(history, ctrl_name.replace(" ", "_"))

            if ctrl_name == "MLP Direct" and hasattr(ctrl, 'save_model'):
                ctrl.save_model()

            progress_bar.progress((i + 1) / len(selected))

        st.session_state["results"] = results
        st.success("✅ Симуляция завершена!")

    # ====================== ПАКЕТНОЕ ОБУЧЕНИЕ MLP ======================
    st.subheader("🚀 Автоматическое пакетное обучение MLP")
    col_a, col_b = st.columns([3, 1])
    with col_a:
        num_runs = st.slider("Количество автоматических запусков", 5, 50, 20, 1)
    with col_b:
        if st.button("🔥 Запустить пакетное обучение MLP", type="primary"):
            simulator = USVSimulator(dt=dt)
            progress_bar = st.progress(0)
            status_text = st.empty()
            results = st.session_state.get("results", {})

            for run in range(num_runs):
                status_text.text(f"Запуск {run + 1} из {num_runs}...")
                ctrl = MLPController()

                history = simulator.run(ctrl, t_max=t_max)
                results[f"MLP Direct (Run {run + 1})"] = history

                if hasattr(ctrl, 'save_model'):
                    ctrl.save_model()

                progress_bar.progress((run + 1) / num_runs)

            # Важно: сохраняем результаты в session_state
            st.session_state["results"] = results
            st.success(f"✅ Пакетное обучение завершено ({num_runs} запусков)! Модель сохранена.")
            st.rerun()  # ← Это заставляет интерфейс обновиться и показать графики
with tab2:
    if "results" in st.session_state:
        for name, hist in st.session_state["results"].items():
            st.subheader(f"Результаты — {name}")
            metrics = calculate_metrics(hist)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("RMSE", f"{metrics['RMSE']:.2f} м")
            c2.metric("Макс. ошибка", f"{metrics['Max_error']:.2f} м")
            c3.metric("Энергия", f"{metrics['Energy']:.1f} Дж")
            c4.metric("Успех", "✅" if metrics["Success"] else "❌")

            plot_animation(hist, trajectory)

            # Графики ошибок и управления
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist["t"], y=hist["error"], name="Ошибка слежения", line=dict(color="red")))
            st.plotly_chart(fig, use_container_width=True)

with tab3:
    if "results" in st.session_state:
        st.subheader("Сравнительная таблица")
        data = []
        for name, hist in st.session_state["results"].items():
            m = calculate_metrics(hist)
            data.append([name, m["RMSE"], m["Max_error"], m["Energy"], "✅" if m["Success"] else "❌"])
        st.table(pd.DataFrame(data, columns=["Контроллер", "RMSE", "Max error", "Энергия", "Успех"]))

        st.download_button("Скачать все результаты (CSV)",
                           data=pd.concat([pd.DataFrame(hist) for hist in st.session_state["results"].values()]).to_csv(),
                           file_name="usv_experiment_full.csv")

st.caption("Проект полностью готов к защите диплома. Код модульный, научный, воспроизводимый.")