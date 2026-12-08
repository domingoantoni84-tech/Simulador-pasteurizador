import base64
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

st.set_page_config(
    page_title="Simulador Predictivo - Pasteurizador de Cerveza",
    layout="wide",
)

CP_BEER = 4180.0
BOTTLE_IMG_PATHS = ["assets/botella.png", "botella.png"]

VOLUME_DEFAULTS = {
    330: {"can": (57.8, 10.5), "bottle": (61.5, 220.0)},
    340: {"can": (58.0, 11.0), "bottle": (61.8, 230.0)},
    500: {"can": (66.0, 14.5), "bottle": (68.5, 310.0)},
    710: {"can": (73.7, 34.0), "bottle": (78.0, 460.0)},
    740: {"can": (75.0, 35.5), "bottle": (79.5, 480.0)},
    970: {"can": (87.0, 42.0), "bottle": (87.4, 665.0)},
    1000: {"can": (88.0, 44.0), "bottle": (88.5, 690.0)},
    1200: {"can": (92.0, 50.0), "bottle": (94.0, 790.0)},
}

MATERIAL_PROPS = {
    "Aluminio (Lata)": {"key": "can", "cp": 900.0, "u_up": 515.0, "u_down": 485.0},
    "Vidrio (Botella)": {"key": "bottle", "cp": 840.0, "u_up": 240.0, "u_down": 225.0},
}

RECIPES_DB = {
    "001 - 354ml Can - 30 PU, 90000 Bph CS": {
        "product_no": "001",
        "name": "354ml Can - 30 PU, 90000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 30.0,
        "capacity_bph": 90000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 42.0, 55.0, 63.0, 64.0, 63.5, 56.0, 43.0, 32.0, 27.0, 24.0],
    },
    "002 - 354ml Can - 10 PU, 90000 Bph CS": {
        "product_no": "002",
        "name": "354ml Can - 10 PU, 90000 Bph CS",
        "volume_ml": 354,
        "setpoint_pu": 12.2,
        "capacity_bph": 90000,
        "diameter_m": 0.06612,
        "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509,
        "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 36.0, 48.0, 59.0, 61.0, 60.5, 52.0, 40.0, 31.0, 26.0, 24.0],
    },
    "006 - 473ml Can - 34 PU, 79000 Bph CS": {
        "product_no": "006",
        "name": "473ml Can - 34 PU, 79000 Bph CS",
        "volume_ml": 473,
        "setpoint_pu": 35.0,
        "capacity_bph": 79000,
        "diameter_m": 0.066,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065,
        "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 44.0, 57.0, 64.0, 65.0, 64.5, 57.0, 44.0, 32.0, 27.0, 24.0],
    },
    "011 - 710ml Can - 30 PU, 60000 Bph CS": {
        "product_no": "011",
        "name": "710ml Can - 30 PU, 60000 Bph CS",
        "volume_ml": 710,
        "setpoint_pu": 30.0,
        "capacity_bph": 60000,
        "diameter_m": 0.0737,
        "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034,
        "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 43.0, 56.0, 63.5, 64.5, 64.0, 56.5, 43.0, 32.0, 27.0, 24.0],
    },
    "017 - 355ml Bottle - 10 PU, 85000 Bph CS": {
        "product_no": "017",
        "name": "355ml Bottle - 10 PU, 85000 Bph CS",
        "volume_ml": 355,
        "setpoint_pu": 10.6,
        "capacity_bph": 85000,
        "diameter_m": 0.0618,
        "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083,
        "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 39.0, 52.0, 61.5, 63.0, 62.5, 54.0, 41.5, 31.5, 26.5, 24.0],
    },
    "021 - 975ml Bottle - 30 PU, 21000 Bph CS": {
        "product_no": "021",
        "name": "975ml Bottle - 30 PU, 21000 Bph CS",
        "volume_ml": 975,
        "setpoint_pu": 30.0,
        "capacity_bph": 21000,
        "diameter_m": 0.0874,
        "heat_capacity_jk": 4781.46,
        "avg_heat_up_coeff": 0.001989,
        "avg_heat_down_coeff": 0.001798,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 31.6,
        "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 45.0, 58.0, 64.5, 65.5, 65.0, 57.5, 44.0, 32.0, 27.0, 24.0],
    },
    "026 - Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS": {
        "product_no": "026",
        "name": "Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS",
        "volume_ml": 411,
        "setpoint_pu": 10.6,
        "capacity_bph": 85000,
        "diameter_m": 0.06071,
        "heat_capacity_jk": 1733.09,
        "avg_heat_up_coeff": 0.008016,
        "avg_heat_down_coeff": 0.006618,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 21.93,
        "min_temp_pu_pickup_c": 50.0,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 33.0, 46.0, 55.5, 60.5, 61.0, 60.5, 43.0, 34.0, 29.0, 22.0],
    },
    "999 - Boil-out": {
        "product_no": "999",
        "name": "Boil-out",
        "volume_ml": 500,
        "setpoint_pu": 1.0,
        "capacity_bph": 0,
        "diameter_m": 0.06,
        "heat_capacity_jk": 2000.0,
        "avg_heat_up_coeff": 0.0,
        "avg_heat_down_coeff": 0.0,
        "infeed_temp_c": 4.5,
        "discharge_temp_c": 0.0,
        "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": [25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0],
    },
}


def _img_to_data_uri(img_path: str) -> str:
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def adapt_zone_setpoints(raw_sp, n_zones: int) -> list[float]:
    if not raw_sp:
        base = np.linspace(29.0, 62.5, max(1, n_zones // 2 + 1))
        cool = np.linspace(55.0, 24.0, max(1, n_zones - len(base)))
        arr = np.concatenate([base, cool])[:n_zones]
        arr = np.pad(arr, (0, max(0, n_zones - len(arr))), constant_values=25.0)
        return [round(float(v), 1) for v in arr]
    arr = np.asarray(raw_sp, dtype=float)
    if len(arr) == n_zones:
        return [round(float(v), 1) for v in arr]
    return [
        round(float(v), 1)
        for v in np.interp(np.linspace(0.0, 1.0, n_zones), np.linspace(0.0, 1.0, len(arr)), arr)
    ]


def bph_to_speed_ms(
    bph: float,
    diameter_m: float,
    belt_width_m: float,
    decks: int,
    packing_eff: float = 0.82,
) -> float:
    d_safe = max(float(diameter_m), 0.01)
    footprint = max((d_safe ** 2) / max(packing_eff, 0.2), 1e-4)
    total_per_meter = max(float(belt_width_m) / footprint, 1.0) * max(int(decks), 1)
    return (float(bph) / 3600.0) / total_per_meter


def speed_ms_to_bph(
    speed_ms: float,
    diameter_m: float,
    belt_width_m: float,
    decks: int,
    packing_eff: float = 0.82,
) -> float:
    d_safe = max(float(diameter_m), 0.01)
    footprint = max((d_safe ** 2) / max(packing_eff, 0.2), 1e-4)
    total_per_meter = max(float(belt_width_m) / footprint, 1.0) * max(int(decks), 1)
    return float(speed_ms) * 3600.0 * total_per_meter


def compute_initial_recipe_params(
    volume_ml: int,
    material: str,
    target_pu: float,
    capacity_bph: float,
    decks: int,
    n_zones: int,
    infeed_temp_c: float = 4.5,
    discharge_temp_c: float = 29.5,
) -> dict:
    props = MATERIAL_PROPS[material]
    diam_mm, cont_g = VOLUME_DEFAULTS[int(volume_ml)][props["key"]]
    m_liq_kg = volume_ml * 1e-3 * 1.005
    m_env_kg = cont_g * 1e-3
    d_m = max(diam_mm * 1e-3, 0.01)
    h_m = (4.0 * (volume_ml * 1e-6) / (np.pi * (d_m ** 2))) * 1.08
    area_eff_m2 = np.pi * d_m * h_m + 0.5 * np.pi * (d_m ** 2)
    heat_capacity_jk = m_liq_kg * CP_BEER + m_env_kg * props["cp"]
    return {
        "product_no": f"GEN-{volume_ml}",
        "name": f"{volume_ml}ml {props['key'].upper()} ({decks}P) - {target_pu:.1f} PU",
        "volume_ml": int(volume_ml),
        "setpoint_pu": float(target_pu),
        "capacity_bph": int(round(capacity_bph)),
        "diameter_m": round(d_m, 5),
        "heat_capacity_jk": round(heat_capacity_jk, 2),
        "avg_heat_up_coeff": round((props["u_up"] * area_eff_m2) / heat_capacity_jk, 6),
        "avg_heat_down_coeff": round((props["u_down"] * area_eff_m2) / heat_capacity_jk, 6),
        "infeed_temp_c": float(infeed_temp_c),
        "discharge_temp_c": float(discharge_temp_c),
        "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
        "zone_setpoints_c": adapt_zone_setpoints(None, n_zones),
    }


def simulate_tunnel(
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    rec: dict,
    dx_m: float = 0.15,
):
    t_prod = float(rec["infeed_temp_c"])
    pu_acc = 0.0
    pos_m = 0.0
    x_list, t_list, sp_list, pu_list, z_list = [], [], [], [], []
    safe_speed = max(float(speed_ms), 1e-5)

    for idx, (z_temp, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        steps = max(1, int(round(float(z_len) / dx_m)))
        step_len = float(z_len) / steps
        step_dt = step_len / safe_speed
        for _ in range(steps):
            k = (
                float(rec["avg_heat_up_coeff"])
                if float(z_temp) >= t_prod
                else float(rec["avg_heat_down_coeff"])
            )
            t_prod = t_prod + (float(z_temp) - t_prod) * (1.0 - np.exp(-k * step_dt))
            if t_prod >= float(rec["min_temp_pu_pickup_c"]):
                pu_acc += (step_dt / 60.0) * (
                    10.0 ** ((t_prod - float(rec["past_par_x"])) / float(rec["past_par_z"]))
                )
            pos_m += step_len
            x_list.append(round(pos_m, 2))
            t_list.append(round(t_prod, 2))
            sp_list.append(round(float(z_temp), 1))
            pu_list.append(round(pu_acc, 2))
            z_list.append(f"Cámara {idx}")

    df_prof = pd.DataFrame(
        {
            "Distancia (m)": x_list,
            "Cámara": z_list,
            "Setpoint Cámara (°C)": sp_list,
            "Temperatura de la botella (°C)": t_list,
            "UPs Acumuladas": pu_list,
        }
    )
    return df_prof, float(pu_acc), float(t_prod), float(max(t_list) if t_list else t_prod)


def optimize_setpoints(
    rec: dict,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    base_temps: np.ndarray,
    max_peak_c: float = 63.5,
) -> list[float]:
    n = len(base_temps)
    cut = max(2, n - 2)
    opt_idx = list(range(1, cut)) + list(range(cut, n))
    bounds = [(48.0, 74.0) for _ in range(1, cut)] + [(18.0, 45.0) for _ in range(cut, n)]

    def loss_fn(x):
        cand = base_temps.copy()
        cand[opt_idx] = x
        _, pu_f, t_out, t_peak = simulate_tunnel(cand, zone_lengths_m, speed_ms, rec)
        return (
            12.0 * (pu_f - float(rec["setpoint_pu"])) ** 2
            + 5.0 * max(0.0, t_out - float(rec["discharge_temp_c"])) ** 2
            + 25.0 * max(0.0, t_peak - max_peak_c) ** 2
            + 0.05 * float(np.sum(np.diff(cand) ** 2))
        )

    res = minimize(loss_fn, base_temps[opt_idx].copy(), method="L-BFGS-B", bounds=bounds)
    out = base_temps.copy()
    out[opt_idx] = np.round(res.x, 1)
    return [float(v) for v in out]


def build_plotly_chart(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
    cursor_dist_m: float | None = None,
):
    df_clean = df_prof.copy()
    for col in ["Distancia (m)", "Setpoint Cámara (°C)", "Temperatura de la botella (°C)", "UPs Acumuladas"]:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").ffill().bfill().fillna(0.0)
    df_clean["Cámara"] = df_clean["Cámara"].fillna("Cámara 1").astype(str)

    fig = go.Figure()

    x_pos = 0.0
    for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        x_next = x_pos + float(z_len)
        sp_val = round(float(sp_c), 1)
        fig.add_trace(
            go.Bar(
                x=[x_pos],
                y=[sp_val],
                width=[float(z_len)],
                offset=0.0,
                name="Setpoint Cámara (°C)",
                legendgroup="camaras",
                showlegend=(idx == 1),
                marker=dict(
                    color="rgba(29, 111, 242, 0.28)",
                    line=dict(color="rgba(96, 165, 250, 0.85)", width=1.0),
                ),
                hovertemplate=(
                    f"<b>Cámara {idx}</b><br>"
                    f"Tramo: {x_pos:.2f} m – {x_next:.2f} m<br>"
                    f"Setpoint Cámara: <b>{sp_val:.1f} °C</b><extra></extra>"
                ),
            )
        )
        x_pos = x_next

    fig.add_trace(
        go.Scatter(
            x=df_clean["Distancia (m)"],
            y=df_clean["Temperatura de la botella (°C)"],
            mode="lines",
            name="Temp. Botella (°C)",
            line=dict(color="#ff2b2b", width=3.0),
            customdata=np.stack(
                [
                    df_clean["Cámara"].values,
                    df_clean["Setpoint Cámara (°C)"].values,
                    df_clean["UPs Acumuladas"].values,
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>Distancia: %{x:.2f} m</b> (%{customdata[0]})<br>"
                "Setpoint Cámara: <b>%{customdata[1]:.1f} °C</b><br>"
                "Temp. Botella: <b>%{y:.2f} °C</b><br>"
                "UPs Acumuladas: <b>%{customdata[2]:.2f}</b><extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_clean["Distancia (m)"],
            y=df_clean["UPs Acumuladas"],
            mode="lines",
            name="UPs Acumuladas",
            yaxis="y2",
            fill="tozeroy",
            fillcolor="rgba(230, 214, 25, 0.24)",
            line=dict(color="#f5e027", width=2.2),
            customdata=np.stack(
                [
                    df_clean["Cámara"].values,
                    df_clean["Setpoint Cámara (°C)"].values,
                    df_clean["Temperatura de la botella (°C)"].values,
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>Distancia: %{x:.2f} m</b> (%{customdata[0]})<br>"
                "UPs Acumuladas: <b>%{y:.2f}</b><br>"
                "Temp. Botella: <b>%{customdata[2]:.2f} °C</b><br>"
                "Setpoint Cámara: <b>%{customdata[1]:.1f} °C</b><extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=float(max_peak_c),
        line_dash="dash",
        line_color="#ffa500",
        line_width=1.4,
        annotation_text=f"Máx. Temp: {float(max_peak_c):.1f} °C",
        annotation_position="top left",
    )
    fig.add_hline(
        y=float(target_pu),
        yref="y2",
        line_dash="dash",
        line_color="#2ecc71",
        line_width=1.4,
        annotation_text=f"Obj: {float(target_pu):.1f} UP",
        annotation_position="bottom right",
    )

    if cursor_dist_m is not None:
        fig.add_vline(
            x=float(cursor_dist_m),
            line_color="#38bdf8",
            line_width=2.0,
        )

    max_y1 = max(
        float(df_clean["Setpoint Cámara (°C)"].max()) if not df_clean.empty else 65.0,
        float(df_clean["Temperatura de la botella (°C)"].max()) if not df_clean.empty else 65.0,
        float(max_peak_c),
        65.0,
    )
    max_y2 = max(
        float(df_clean["UPs Acumuladas"].max()) if not df_clean.empty else 1.0,
        float(target_pu),
        1.0,
    )

    fig.update_layout(
        title=dict(text=title_text, y=0.98, x=0.0, xanchor="left"),
        height=470,
        hovermode="x unified",
        paper_bgcolor="#111317",
        plot_bgcolor="#111317",
        font=dict(color="#f9fafb"),
        xaxis=dict(
            title="Distancia del Túnel (m)",
            gridcolor="#262b34",
            zeroline=False,
        ),
        yaxis=dict(
            title="Temperatura (°C)",
            range=[0, max_y1 * 1.08],
            gridcolor="#262b34",
            zeroline=False,
        ),
        yaxis2=dict(
            title="UPs Acumuladas",
            overlaying="y",
            side="right",
            range=[0, max_y2 * 1.12],
            showgrid=False,
            zeroline=False,
            tickfont=dict(color="#f5e027"),
            titlefont=dict(color="#f5e027"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(24, 27, 32, 0.92)",
            bordercolor="#2d333b",
            borderwidth=1,
        ),
        margin=dict(l=55, r=60, t=115, b=50),
    )
    return fig


def build_matplotlib_fallback(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
    cursor_dist_m: float | None = None,
):
    style_ctx = {
        "figure.facecolor": "#111317",
        "axes.facecolor": "#111317",
        "axes.edgecolor": "#2c313a",
        "axes.labelcolor": "#e5e7eb",
        "xtick.color": "#d1d5db",
        "ytick.color": "#d1d5db",
        "text.color": "#f9fafb",
        "grid.color": "#262b34",
    }
    with plt.rc_context(style_ctx):
        fig, ax1 = plt.subplots(figsize=(11.5, 5.0), dpi=110)

        x_pos = 0.0
        for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
            ax1.bar(
                x_pos,
                float(sp_c),
                width=float(z_len),
                align="edge",
                color="#1d6ff2",
                alpha=0.30,
                edgecolor="#60a5fa",
                linewidth=1.0,
                label="Setpoint Cámara (°C)" if idx == 1 else "_nolegend_",
            )
            x_pos += float(z_len)

        ax1.plot(
            df_prof["Distancia (m)"],
            df_prof["Temperatura de la botella (°C)"],
            color="#ff2b2b",
            linewidth=2.6,
            label="Temp. Botella (°C)",
            zorder=4,
        )
        ax1.axhline(
            float(max_peak_c),
            color="#ffa500",
            linestyle="--",
            linewidth=1.2,
            label=f"Máx. Temp: {max_peak_c:.1f} °C",
            zorder=3,
        )
        if cursor_dist_m
