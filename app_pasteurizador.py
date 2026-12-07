import json
import os

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
BOTTLE_IMG_PATHS = ["assets/botella.jpg", "botella.jpg"]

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


def build_altair_chart(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
):
    stride = max(1, len(df_prof) // 220)
    df_sub = df_prof.iloc[::stride].copy()
    if not df_prof.empty and (
        df_sub.empty or df_sub.iloc[-1]["Distancia (m)"] != df_prof.iloc[-1]["Distancia (m)"]
    ):
        df_sub = pd.concat([df_sub, df_prof.iloc[[-1]]], ignore_index=True)

    df_sub["Setpoint Cámara (°C)"] = (
        pd.to_numeric(df_sub["Setpoint Cámara (°C)"], errors="coerce").ffill().bfill().fillna(0.0)
    )
    df_sub["Temperatura de la botella (°C)"] = (
        pd.to_numeric(df_sub["Temperatura de la botella (°C)"], errors="coerce")
        .ffill()
        .bfill()
        .fillna(0.0)
    )
    df_sub["UPs Acumuladas"] = (
        pd.to_numeric(df_sub["UPs Acumuladas"], errors="coerce").ffill().bfill().fillna(0.0)
    )

    cam_rows = []
    x_pos = 0.0
    for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        x_next = x_pos + float(z_len)
        cam_rows.append(
            {
                "Cámara": f"Cámara {idx}",
                "x0": round(x_pos, 2),
                "x1": round(x_next, 2),
                "Setpoint_Camara": float(sp_c),
            }
        )
        x_pos = x_next
    df_cam = pd.DataFrame(cam_rows)

    max_temp_val = max(
        float(df_sub["Setpoint Cámara (°C)"].max()) if not df_sub.empty else 65.0,
        float(df_sub["Temperatura de la botella (°C)"].max()) if not df_sub.empty else 65.0,
        float(max_peak_c),
        65.0,
    )
    max_pu_val = max(
        float(df_sub["UPs Acumuladas"].max()) if not df_sub.empty else 1.0,
        float(target_pu),
        1.0,
    )

    df_sub["UP_escalada"] = (df_sub["UPs Acumuladas"] / max_pu_val) * max_temp_val
    target_pu_escalado = (float(target_pu) / max_pu_val) * max_temp_val

    hover = alt.selection_point(
        fields=["Distancia (m)"],
        nearest=True,
        on="pointermove",
        empty=False,
    )

    camaras_bars = (
        alt.Chart(df_cam)
        .mark_rect(color="#1d6ff2", opacity=0.25, stroke="#60a5fa", strokeWidth=1.0)
        .encode(
            x=alt.X("x0:Q", title="Distancia del Túnel (m)"),
            x2="x1:Q",
            y=alt.Y(
                "Setpoint_Camara:Q",
                title="Temperatura (°C)",
                scale=alt.Scale(domain=[0, max_temp_val * 1.06]),
            ),
            y2=alt.datum(0),
        )
    )

    pu_area = (
        alt.Chart(df_sub)
        .mark_area(
            color="#e6d619",
            fillOpacity=0.28,
            line={"color": "#f5e027", "strokeWidth": 2.2},
        )
        .encode(
            x=alt.X("Distancia (m):Q"),
            y=alt.Y("UP_escalada:Q", scale=alt.Scale(domain=[0, max_temp_val * 1.06])),
        )
    )

    botella_line = (
        alt.Chart(df_sub)
        .mark_line(color="#ff2b2b", strokeWidth=3.0)
        .encode(
            x=alt.X("Distancia (m):Q"),
            y=alt.Y(
                "Temperatura de la botella (°C):Q",
                scale=alt.Scale(domain=[0, max_temp_val * 1.06]),
            ),
        )
    )

    puntos_botella = (
        alt.Chart(df_sub)
        .mark_circle(size=85, color="#ffffff", stroke="#ff2b2b", strokeWidth=2.2)
        .encode(
            x=alt.X("Distancia (m):Q"),
            y=alt.Y("Temperatura de la botella (°C):Q"),
            opacity=alt.condition(hover, alt.value(1.0), alt.value(0.0)),
        )
    )

    puntos_pu = (
        alt.Chart(df_sub)
        .mark_circle(size=65, color="#f5e027", stroke="#111317", strokeWidth=1.5)
        .encode(
            x=alt.X("Distancia (m):Q"),
            y=alt.Y("UP_escalada:Q"),
            opacity=alt.condition(hover, alt.value(1.0), alt.value(0.0)),
        )
    )

    guia_hover = (
        alt.Chart(df_sub)
        .mark_rule(color="#9ca3af", strokeDash=[3, 3], strokeWidth=1.2)
        .encode(
            x=alt.X("Distancia (m):Q"),
            opacity=alt.condition(hover, alt.value(0.85), alt.value(0.0)),
            tooltip=[
                alt.Tooltip("Distancia (m):Q", title="Distancia (m)", format=".2f"),
                alt.Tooltip("Cámara:N", title="Cámara"),
                alt.Tooltip(
                    "Setpoint Cámara (°C):Q",
                    title="Setpoint Cámara (°C)",
                    format=".1f",
                ),
                alt.Tooltip(
                    "Temperatura de la botella (°C):Q",
                    title="Temperatura de la botella (°C)",
                    format=".2f",
                ),
                alt.Tooltip("UPs Acumuladas:Q", title="UPs Acumuladas", format=".2f"),
            ],
        )
        .add_params(hover)
    )

    ref_df = pd.DataFrame({"y_max_t": [float(max_peak_c)], "y_obj_pu": [target_pu_escalado]})
    max_temp_rule = (
        alt.Chart(ref_df)
        .mark_rule(color="#ffa500", strokeDash=[5, 4], strokeWidth=1.4)
        .encode(y="y_max_t:Q")
    )
    target_pu_rule = (
        alt.Chart(ref_df)
        .mark_rule(color="#2ecc71", strokeDash=[5, 4], strokeWidth=1.4)
        .encode(y="y_obj_pu:Q")
    )

    return (
        alt.layer(
            camaras_bars,
            pu_area,
            botella_line,
            max_temp_rule,
            target_pu_rule,
            puntos_pu,
            puntos_botella,
            guia_hover,
        )
        .properties(title=title_text, height=430)
    )


def build_matplotlib_fallback(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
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
        fig, ax1 = plt.subplots(figsize=(11, 4.3), dpi=105)
        x_pos = 0.0
        for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
            ax1.bar(
                x_pos,
                float(sp_c),
                width=float(z_len),
                align="edge",
                color="#1d6ff2",
                alpha=0.32,
                edgecolor="#60a5fa",
                linewidth=1.0,
                label="Setpoint Cámara (°C)" if idx == 1 else "_nolegend_",
            )
            x_pos += float(z_len)

        ax1.plot(
            df_prof["Distancia (m)"],
            df_prof["Temperatura de la botella (°C)"],
            color="#ff2b2b",
            linewidth=2.5,
            label="Temperatura de la botella",
        )
        ax1.axhline(
            float(max_peak_c),
            color="#ffa500",
            linestyle="--",
            linewidth=1.2,
            label=f"Máx. Temp: {max_peak_c:.1f} °C",
        )
        ax1.set_xlabel("Distancia del Túnel (m)")
        ax1.set_ylabel("Temperatura (°C)")
        ax1.grid(axis="y", linestyle=":", linewidth=0.7)

        ax2 = ax1.twinx()
        ax2.fill_between(
            df_prof["Distancia (m)"],
            0.0,
            df_prof["UPs Acumuladas"],
            color="#e6d619",
            alpha=0.28,
            label="UPs Acumuladas",
        )
        ax2.plot(
            df_prof["Distancia (m)"],
            df_prof["UPs Acumuladas"],
            color="#f5e027",
            linewidth=2.0,
        )
        ax2.axhline(
            float(target_pu),
            color="#2ecc71",
            linestyle="--",
            linewidth=1.2,
            label=f"Obj: {target_pu:.1f} UP",
        )
        ax2.set_ylabel("UPs Acumuladas", color="#f5e027")
        ax2.tick_params(axis="y", colors="#f5e027")
        ax2.set_ylim(bottom=0.0)

        ax1.set_title(title_text, fontsize=11.5, pad=10)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(
            h1 + h2,
            l1 + l2,
            loc="upper right",
            facecolor="#181b20",
            edgecolor="#2d333b",
            fontsize=8.5,
        )
        fig.tight_layout()
        return fig


def main():
    st.title("Simulador Predictivo - Pasteurizador de Cerveza")
    st.caption(
        "Generador de Recetas con edición directa de parámetros, setpoints por cámara, "
        "cadencia en BPH (1 o 2 pisos), KPIs y UPs acumuladas."
    )

    if "opt_map" not in st.session_state:
        st.session_state.opt_map = {}

    with st.sidebar:
        st.header("Configuración de Túnel y Receta")
        modo = st.radio(
            "Modo de receta",
            ["Generador de Recetas", "Receta de Base de Datos (tabProduct)"],
        )
        arquitectura = st.selectbox(
            "Arquitectura del Túnel",
            ["1 Piso (Single-Deck)", "2 Pisos (Double-Deck)"],
        )
        decks = 1 if "1 Piso" in arquitectura else 2
        n_zones = st.selectbox("Número de Cámaras / Zonas", [9, 10, 11, 12], index=2)
        total_len = st.number_input(
            "Longitud Total del Túnel (m)",
            min_value=10.0,
            max_value=45.0,
            value=22.0,
            step=0.5,
        )
        belt_width = st.slider(
            "Ancho Útil del Pasteurizador (m)",
            min_value=1.5,
            max_value=6.0,
            value=4.5,
            step=0.1,
        )

        if modo == "Generador de Recetas":
            vol_base = st.selectbox(
                "Volumen base (ml)",
                [330, 340, 500, 710, 740, 970, 1000, 1200],
                index=0,
            )
            material_sel = st.selectbox("Material del envase", list(MATERIAL_PROPS.keys()))
            def_bph = (65000 if "Aluminio" in material_sel else 32000) * decks
            base_rec = compute_initial_recipe_params(
                volume_ml=vol_base,
                material=material_sel,
                target_pu=12.0,
                capacity_bph=def_bph,
                decks=decks,
                n_zones=n_zones,
                infeed_temp_c=4.5,
                discharge_temp_c=29.5,
            )
            rec_token = f"gen_{vol_base}_{material_sel}_{decks}_{n_zones}"
        else:
            receta_key = st.selectbox("Seleccionar receta (tabProduct)", list(RECIPES_DB.keys()))
            base_rec = RECIPES_DB[receta_key].copy()
            base_rec["capacity_bph"] = (
                int(base_rec["capacity_bph"] * decks)
                if base_rec["capacity_bph"] > 0
                else 20000 * decks
            )
            rec_token = f"db_{base_rec['product_no']}_{decks}_{n_zones}"

    st.subheader("Parámetros Editables de la Receta")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        setpoint_pu = st.number_input(
            "setpoint_pu (UPs Obj.)",
            min_value=0.1,
            max_value=150.0,
            value=float(base_rec["setpoint_pu"]),
            step=0.5,
            key=f"p_pu_{rec_token}",
        )
        volumen_ml = st.number_input(
            "Volumen neto (ml)",
            min_value=100,
            max_value=2500,
            value=int(base_rec.get("volume_ml", 330)),
            step=10,
            key=f"p_vol_{rec_token}",
        )
    with p2:
        capacity_bph = st.number_input(
            "capacity_bph (BPH)",
            min_value=500,
            max_value=250000,
            value=int(base_rec["capacity_bph"]),
            step=1000,
            key=f"p_bph_{rec_token}",
        )
        heat_capacity_jk = st.number_input(
            "heat_capacity_jk (J/K)",
            min_value=100.0,
            max_value=20000.0,
            value=float(base_rec["heat_capacity_jk"]),
            step=50.0,
            format="%.2f",
            key=f"p_hc_{rec_token}",
        )
    with p3:
        avg_heat_up_coeff = st.number_input(
            "avg_heat_up_coeff",
            min_value=0.0,
            max_value=0.1,
            value=float(base_rec["avg_heat_up_coeff"]),
            step=0.0005,
            format="%.6f",
            key=f"p_kup_{rec_token}",
        )
        avg_heat_down_coeff = st.number_input(
            "avg_heat_down_coeff",
            min_value=0.0,
            max_value=0.1,
            value=float(base_rec["avg_heat_down_coeff"]),
            step=0.0005,
            format="%.6f",
            key=f"p_kdown_{rec_token}",
        )
    with p4:
        infeed_temp_c = st.number_input(
            "infeed_temp_c (°C)",
            min_value=-2.0,
            max_value=40.0,
            value=float(base_rec["infeed_temp_c"]),
            step=0.5,
            key=f"p_tin_{rec_token}",
        )
        discharge_temp_c = st.number_input(
            "discharge_temp_c (°C)",
            min_value=0.0,
            max_value=50.0,
            value=float(base_rec["discharge_temp_c"]),
            step=0.5,
            key=f"p_tout_{rec_token}",
        )

    diam_from_vol_m = (
        max(
            ((volumen_ml * 1e-6) / (np.pi * 0.08)) ** 0.5,
            float(base_rec.get("diameter_m", 0.065)),
        )
        if modo == "Generador de Recetas"
        else float(base_rec.get("diameter_m", 0.065))
    )

    receta_activa = {
        **base_rec,
        "name": f"{base_rec['name']} | {volumen_ml}ml | {setpoint_pu:.1f} PU",
        "volume_ml": int(volumen_ml),
        "setpoint_pu": float(setpoint_pu),
        "capacity_bph": int(capacity_bph),
        "heat_capacity_jk": float(heat_capacity_jk),
        "avg_heat_up_coeff": float(avg_heat_up_coeff),
        "avg_heat_down_coeff": float(avg_heat_down_coeff),
        "infeed_temp_c": float(infeed_temp_c),
        "discharge_temp_c": float(discharge_temp_c),
        "diameter_m": diam_from_vol_m,
    }

    speed_ms = bph_to_speed_ms(capacity_bph, receta_activa["diameter_m"], belt_width, decks)
    bph_real = speed_ms_to_bph(speed_ms, receta_activa["diameter_m"], belt_width, decks)

    preset_temps = adapt_zone_setpoints(receta_activa.get("zone_setpoints_c"), n_zones)
    active_temps = st.session_state.opt_map.get(rec_token, preset_temps)
    zone_lengths = np.full(n_zones, total_len / n_zones)

    st.subheader("Variables Operativas: Setpoints de Temperatura por Cámara")
    zone_temps = []
    for start_i in range(0, n_zones, 6):
        row_cols = st.columns(6)
        for j in range(6):
            idx = start_i + j
            if idx < n_zones:
                with row_cols[j]:
                    val = st.number_input(
                        f"Cámara {idx + 1} (°C)",
                        min_value=10.0,
                        max_value=95.0,
                        value=float(active_temps[idx]),
                        step=0.5,
                        key=f"sp_{rec_token}_{idx}",
                    )
                    zone_temps.append(val)

    zone_temps_arr = np.asarray(zone_temps, dtype=float)

    if st.button("Auto-optimizar Setpoints para UPs Objetivo"):
        st.session_state.opt_map[rec_token] = optimize_setpoints(
            receta_activa, zone_lengths, speed_ms, zone_temps_arr
        )
        st.rerun()

    df_prof, pu_final, t_discharge, t_peak = simulate_tunnel(
        zone_temps_arr, zone_lengths, speed_ms, receta_activa
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "UPs Acumuladas Predichas",
        f"{pu_final:.2f}",
        delta=f"Obj: {receta_activa['setpoint_pu']:.1f}",
    )
    k2.metric("Cadencia Operativa", f"{bph_real:,.0f} BPH", delta=arquitectura)
    k3.metric("Velocidad Cinta", f"{speed_ms:.4f} m/s")
    k4.metric(
        "Temp. Descarga",
        f"{t_discharge:.2f} °C",
        delta=f"Lím: {receta_activa['discharge_temp_c']:.1f} °C",
    )
    k5.metric("Temp. Pico Botella", f"{t_peak:.2f} °C")

    st.markdown(
        "**Leyenda:** Barras azules = Setpoint Cámara (°C) | "
        "Línea roja = Temperatura de la botella | "
        "Área amarilla translúcida = UPs Acumuladas"
    )
    chart_title = f"Perfil Térmico y UPs Acumuladas — {receta_activa['name']}"
    try:
        chart_obj = build_altair_chart(
            df_prof,
            zone_temps_arr,
            zone_lengths,
            receta_activa["setpoint_pu"],
            63.5,
            chart_title,
        )
        st.altair_chart(chart_obj, use_container_width=True)
    except Exception:
        fig_fb = build_matplotlib_fallback(
            df_prof,
            zone_temps_arr,
            zone_lengths,
            receta_activa["setpoint_pu"],
            63.5,
            chart_title,
        )
        st.pyplot(fig_fb, use_container_width=True)
        plt.close(fig_fb)

    bottle_img_path = next((p for p in BOTTLE_IMG_PATHS if os.path.exists(p)), None)
    if not df_prof.empty:
        st.markdown("### Inspector de Botella a lo Largo del Túnel")
        max_dist = float(df_prof["Distancia (m)"].max())
        dist_sel = st.slider(
            "Posición de la botella en el túnel (m)",
            min_value=0.0,
            max_value=max(max_dist, 0.1),
            value=min(14.0, max(max_dist, 0.1)),
            step=0.1,
            key="slider_botella_pos",
        )
        idx_near = int((df_prof["Distancia (m)"] - dist_sel).abs().idxmin())
        row_sel = df_prof.loc[idx_near]
        col_img, col_info = st.columns([1, 4])
        with col_img:
            if bottle_img_path:
                st.image(
                    bottle_img_path,
                    caption=f"{row_sel['Cámara']} ({row_sel['Distancia (m)']} m)",
                    width=85,
                )
            else:
                st.markdown("🍺 **Botella**")
                st.caption(f"{row_sel['Cámara']} ({row_sel['Distancia (m)']} m)")
        with col_info:
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Setpoint Cámara (°C)",
                f"{float(row_sel['Setpoint Cámara (°C)']):.1f} °C",
            )
            c2.metric(
                "Temperatura de la botella (°C)",
                f"{float(row_sel['Temperatura de la botella (°C)']):.2f} °C",
            )
            c3.metric(
                "UPs Acumuladas",
                f"{float(row_sel['UPs Acumuladas']):.2f}",
            )

    with st.expander("Detalle de parámetros y tabla de perfil"):
        st.json(receta_activa)
        st.dataframe(df_prof, use_container_width=True)
        st.download_button(
            "Descargar receta (JSON)",
            data=json.dumps(receta_activa, indent=2),
            file_name=f"{receta_activa['name'].replace(' ', '_')}.json",
            mime="application/json",
        )


try:
    main()
except Exception as err:
    st.error("Ocurrió un error al renderizar la aplicación:")
    st.exception(err)
