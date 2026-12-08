import base64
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
    area_eff_m2 = np.pi * d_m * h_m + 0.5
