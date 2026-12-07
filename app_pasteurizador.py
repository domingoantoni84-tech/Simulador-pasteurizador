import json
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
        "product_no": "001", "name": "354ml Can - 30 PU, 90000 Bph CS",
        "volume_ml": 354, "setpoint_pu": 30.0, "capacity_bph": 90000,
        "diameter_m": 0.06612, "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 42.0, 55.0, 63.0, 64.0, 63.5, 56.0, 43.0, 32.0, 27.0, 24.0],
    },
    "002 - 354ml Can - 10 PU, 90000 Bph CS": {
        "product_no": "002", "name": "354ml Can - 10 PU, 90000 Bph CS",
        "volume_ml": 354, "setpoint_pu": 12.2, "capacity_bph": 90000,
        "diameter_m": 0.06612, "heat_capacity_jk": 1492.23,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056,
        "infeed_temp_c": 4.5, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
        "zone_setpoints_c": [29.0, 36.0, 48.0, 59.0, 61.0, 60.5, 52.0, 40.0, 31.0, 26.0, 24.0],
    },
    "006 - 473ml Can - 34 PU, 79000 Bph CS": {
        "product_no": "006", "name": "473ml Can - 34 PU, 79000 Bph CS",
        "volume_ml": 473, "setpoint_pu": 35.0, "capacity_bph": 79000,
        "diameter_m": 0.066, "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065, "avg_heat_down_coeff": 0.0064,
        "infeed_temp_c": 4.5, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 44.0, 57.0, 64.0, 65.0, 64.5, 57.0, 44.0, 32.0, 27.0, 24.0],
    },
    "011 - 710ml Can - 30 PU, 60000 Bph CS": {
        "product_no": "011", "name": "710ml Can - 30 PU, 60000 Bph CS",
        "volume_ml": 710, "setpoint_pu": 30.0, "capacity_bph": 60000,
        "diameter_m": 0.0737, "heat_capacity_jk": 3002.76,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872,
        "infeed_temp_c": 4.5, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 43.0, 56.0, 63.5, 64.5, 64.0, 56.5, 43.0, 32.0, 27.0, 24.0],
    },
    "017 - 355ml Bottle - 10 PU, 85000 Bph CS": {
        "product_no": "017", "name": "355ml Bottle - 10 PU, 85000 Bph CS",
        "volume_ml": 355, "setpoint_pu": 10.6, "capacity_bph": 85000,
        "diameter_m": 0.0618, "heat_capacity_jk": 1733.0,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383,
        "infeed_temp_c": 4.5, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
        "zone_setpoints_c": [29.5, 39.0, 52.0, 61.5, 63.0, 62.5, 54.0, 41.5, 31.5, 26.5, 24.0],
    },
    "021 - 975ml Bottle - 30 PU, 21000 Bph CS": {
        "product_no": "021", "name": "975ml Bottle - 30 PU, 21000 Bph CS",
        "volume_ml": 975, "setpoint_pu": 30.0, "capacity_bph": 21000,
        "diameter_m": 0.0874, "heat_capacity_jk": 4781.46,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798,
        "infeed_temp_c": 4.5, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
        "zone_setpoints_c": [30.0, 45.0, 58.0, 64.5, 65.5, 65.0, 57.5, 44.0, 32.0, 27.0, 24.0],
    },
    "026 - Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS": {
        "product_no": "026", "name": "L
