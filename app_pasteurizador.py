import json
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import minimize

try:
    import torch
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    torch = None
    TORCH_AVAILABLE = False

st.set_page_config(
    page_title="Simulador Predictivo - Pasteurizador de Cerveza",
    layout="wide",
)

# ---------------------------------------------------------------------------
# 1. Constantes físicas y catálogo extraído de tabProduct (31 registros)
# ---------------------------------------------------------------------------
CP_BEER = 4180.0  # J/(kg·K)

MATERIAL_PROPS = {
    "Aluminio (Lata)": {
        "cp": 900.0,
        "u_up": 515.0,
        "u_down": 485.0,
        "u_gap": 200.0,
        "max_dt_shock": 35.0,
    },
    "Vidrio (Botella)": {
        "cp": 840.0,
        "u_up": 240.0,
        "u_down": 225.0,
        "u_gap": 115.0,
        "max_dt_shock": 22.0,
    },
    "PET": {
        "cp": 1200.0,
        "u_up": 210.0,
        "u_down": 195.0,
        "u_gap": 100.0,
        "max_dt_shock": 30.0,
    },
}

RECIPES_KRONES_DB = {
    "001 - 354ml Can - 30 PU, 90000 Bph CS": {
        "id": 1, "product_no": "001", "name": "354ml Can - 30 PU, 90000 Bph CS",
        "setpoint_pu": 30.0, "lowest_pu_allowed": 26.0, "low_alarm_pu": 25.8, "high_alarm_pu": 96.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "002 - 354ml Can - 10 PU, 90000 Bph CS": {
        "id": 2, "product_no": "002", "name": "354ml Can - 10 PU, 90000 Bph CS",
        "setpoint_pu": 12.2, "lowest_pu_allowed": 10.4, "low_alarm_pu": 10.2, "high_alarm_pu": 30.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "003 - 354ml Can - 5 PU, 90000 Bph CS": {
        "id": 3, "product_no": "003", "name": "354ml Can - 5 PU, 90000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "004 - 354ml Can - 8 PU - BUD, 90000 Bph CS": {
        "id": 4, "product_no": "004", "name": "354ml Can - 8 PU - BUD, 90000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 20.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "005 - 354ml Can - 15 PU - Stella, 90000 Bph CS": {
        "id": 5, "product_no": "005", "name": "354ml Can - 15 PU - Stella, 90000 Bph CS",
        "setpoint_pu": 16.9, "lowest_pu_allowed": 15.6, "low_alarm_pu": 15.4, "high_alarm_pu": 46.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "006 - 473ml Can - 34 PU, 79000 Bph CS": {
        "id": 6, "product_no": "006", "name": "473ml Can - 34 PU, 79000 Bph CS",
        "setpoint_pu": 35.0, "lowest_pu_allowed": 34.5, "low_alarm_pu": 34.2, "high_alarm_pu": 96.0,
        "capacity_bph": 79000, "max_speed_ms": 0.01047, "min_speed_ms": 0.003276,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065, "avg_heat_down_coeff": 0.0064, "avg_heat_gap_coeff": 0.0015,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "007 - 473ml Can - Min 14 PU, 83000 Bph CS": {
        "id": 7, "product_no": "007", "name": "473ml Can - Min 14 PU, 83000 Bph CS",
        "setpoint_pu": 14.6, "lowest_pu_allowed": 12.4, "low_alarm_pu": 12.2, "high_alarm_pu": 39.0,
        "capacity_bph": 83000, "max_speed_ms": 0.011, "min_speed_ms": 0.003296,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1992.62,
        "avg_heat_up_coeff": 0.006501, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "008 - 473ml Can - 5 PU, 79000 Bph CS": {
        "id": 8, "product_no": "008", "name": "473ml Can - 5 PU, 79000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 79000, "max_speed_ms": 0.01047, "min_speed_ms": 0.003276,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1992.62,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "010 - 473ml Can - Min 15 PU - Stella, 83000 Bph CS": {
        "id": 10, "product_no": "010", "name": "473ml Can - Min 15 PU - Stella, 83000 Bph CS",
        "setpoint_pu": 17.9, "lowest_pu_allowed": 15.6, "low_alarm_pu": 15.4, "high_alarm_pu": 46.0,
        "capacity_bph": 83000, "max_speed_ms": 0.011, "min_speed_ms": 0.003296,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1992.62,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "011 - 710ml Can - 30 PU, 60000 Bph CS": {
        "id": 11, "product_no": "011", "name": "710ml Can - 30 PU, 60000 Bph CS",
        "setpoint_pu": 30.0, "lowest_pu_allowed": 26.0, "low_alarm_pu": 25.8, "high_alarm_pu": 96.0,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.762,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "012 - 710ml Can - 10 PU, 60000 Bph CS": {
        "id": 12, "product_no": "012", "name": "710ml Can - 10 PU, 60000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 25.0,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "013 - 710ml Can - 5 PU, 60000 Bph CS": {
        "id": 13, "product_no": "013", "name": "710ml Can - 5 PU, 60000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "014 - 710ml Can - 8 PU - BUD, 60000 Bph CS": {
        "id": 14, "product_no": "014", "name": "710ml Can - 8 PU - BUD, 60000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 20.0,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "015 - 710ml Can - 15 PU - Stella, 60000 Bph CS": {
        "id": 15, "product_no": "015", "name": "710ml Can - 15 PU - Stella, 60000 Bph CS",
        "setpoint_pu": 15.9, "lowest_pu_allowed": 15.0, "low_alarm_pu": 14.7, "high_alarm_pu": 37.5,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "016 - 473ml Bottle - 30 PU, 79000 Bph CS": {
        "id": 16, "product_no": "016", "name": "473ml Bottle - 30 PU, 79000 Bph CS",
        "setpoint_pu": 28.0, "lowest_pu_allowed": 26.6, "low_alarm_pu": 27.0, "high_alarm_pu": 79.5,
        "capacity_bph": 79000, "max_speed_ms": 0.01047, "min_speed_ms": 0.003276,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 4992.62,
        "avg_heat_up_coeff": 0.007, "avg_heat_down_coeff": 0.0065, "avg_heat_gap_coeff": 0.002,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "017 - 355ml Bottle - 10 PU, 85000 Bph CS": {
        "id": 17, "product_no": "017", "name": "355ml Bottle - 10 PU, 85000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 30.0,
        "capacity_bph": 85000, "max_speed_ms": 0.009871, "min_speed_ms": 0.002961,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "018 - 355ml Bottle - 5 PU, 90000 Bph CS": {
        "id": 18, "product_no": "018", "name": "355ml Bottle - 5 PU, 90000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 90000, "max_speed_ms": 0.010451, "min_speed_ms": 0.003135,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "019 - 355ml Bottle - 8 PU - BUD, 53000 Bph CS": {
        "id": 19, "product_no": "019", "name": "355ml Bottle - 8 PU - BUD, 53000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 87.5,
        "capacity_bph": 53000, "max_speed_ms": 0.006155, "min_speed_ms": 0.001846,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "020 - 355ml Bottle - 15 PU - Stella, 52000 Bph CS": {
        "id": 20, "product_no": "020", "name": "355ml Bottle - 15 PU - Stella, 52000 Bph CS",
        "setpoint_pu": 15.9, "lowest_pu_allowed": 15.0, "low_alarm_pu": 14.7, "high_alarm_pu": 87.5,
        "capacity_bph": 52000, "max_speed_ms": 0.006038, "min_speed_ms": 0.001812,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "021 - 975ml Bottle - 30 PU, 21000 Bph CS": {
        "id": 21, "product_no": "021", "name": "975ml Bottle - 30 PU, 21000 Bph CS",
        "setpoint_pu": 30.0, "lowest_pu_allowed": 26.0, "low_alarm_pu": 25.8, "high_alarm_pu": 96.0,
        "capacity_bph": 21000, "max_speed_ms": 0.004877, "min_speed_ms": 0.001463,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "022 - 975ml Bottle - 10 PU, 24000 Bph CS": {
        "id": 22, "product_no": "022", "name": "975ml Bottle - 10 PU, 24000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 25.0,
        "capacity_bph": 24000, "max_speed_ms": 0.005574, "min_speed_ms": 0.001672,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "023 - 975ml Bottle - 5 PU, 27000 Bph CS": {
        "id": 23, "product_no": "023", "name": "975ml Bottle - 5 PU, 27000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 27000, "max_speed_ms": 0.006271, "min_speed_ms": 0.001881,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "024 - 975ml Bottle - 8 PU - BUD, 24000 Bph CS": {
        "id": 24, "product_no": "024", "name": "975ml Bottle - 8 PU - BUD, 24000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 20.0,
        "capacity_bph": 24000, "max_speed_ms": 0.005574, "min_speed_ms": 0.001672,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "025 - 975ml Bottle - 15 PU - Stella, 23000 Bph CS": {
        "id": 25, "product_no": "025", "name": "975ml Bottle - 15 PU - Stella, 23000 Bph CS",
        "setpoint_pu": 15.9, "lowest_pu_allowed": 15.0, "low_alarm_pu": 14.7, "high_alarm_pu": 37.5,
        "capacity_bph": 23000, "max_speed_ms": 0.005342, "min_speed_ms": 0.001603,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "026 - Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS": {
        "id": 27, "product_no": "026", "name": "Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 25.0,
        "capacity_bph": 85000, "max_speed_ms": 0.009525, "min_speed_ms": 0.002858,
        "diameter_m": 0.06071, "liquid_weight_kg": 0.411, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1733.088,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 4.0, "discharge_temp_c": 21.93, "min_temp_pu_pickup_c": 50.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "027 - Lata 410 - Brahma Chopp - 10 PU, 85000 Bph CS": {
        "id": 28, "product_no": "027", "name": "Lata 410 - Brahma Chopp - 10 PU, 85000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 25.0,
        "capacity_bph": 85000, "max_speed_ms": 0.009525, "min_speed_ms": 0.002858,
        "diameter_m": 0.06071, "liquid_weight_kg": 0.411, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1733.088,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 4.0, "discharge_temp_c": 21.93, "min_temp_pu_pickup_c": 50.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "028 - Lata 410 - Stella Artois - 15 PU, 85000 Bph CS": {
        "id": 29, "product_no": "028", "name": "Lata 410 - Stella Artois - 15 PU, 85000 Bph CS",
        "setpoint_pu": 15.9, "lowest_pu_allowed": 15.0, "low_alarm_pu": 14.7, "high_alarm_pu": 37.5,
        "capacity_bph": 85000, "max_speed_ms": 0.009525, "min_speed_ms": 0.002858,
        "diameter_m": 0.06071, "liquid_weight_kg": 0.411, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1733.088,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 4.0, "discharge_temp_c": 22.17, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "029 - Lata 410 - Budweiser - 8 PU, 85000 Bph CS": {
        "id": 30, "product_no": "029", "name": "Lata 410 - Budweiser - 8 PU, 85000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 20.0,
        "capacity_bph": 85000, "max_speed_ms": 0.009525, "min_speed_ms": 0.002858,
        "diameter_m": 0.06071, "liquid_weight_kg": 0.411, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1733.088,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 4.0, "discharge_temp_c": 21.71, "min_temp_pu_pickup_c": 50.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "030 - Lata 410 - Quilmes Stout - 25 PU, 85000 Bph CS": {
        "id": 31, "product_no": "030", "name": "Lata 410 - Quilmes Stout - 25 PU, 85000 Bph CS",
        "setpoint_pu": 26.5, "lowest_pu_allowed": 25.0, "low_alarm_pu": 24.5, "high_alarm_pu": 62.5,
        "capacity_bph": 85000, "max_speed_ms": 0.009525, "min_speed_ms": 0.002858,
        "diameter_m": 0.06071, "liquid_weight_kg": 0.411, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1733.088,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 4.0, "discharge_temp_c": 22.65, "min_temp_pu_pickup_c": 50.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "031 - 473ml Can - 30 PU, 72000 Bph CS": {
        "id": 32, "product_no": "031", "name": "473ml Can - 30 PU, 72000 Bph CS",
        "setpoint_pu": 31.8, "lowest_pu_allowed": 30.0, "low_alarm_pu": 29.4, "high_alarm_pu": 75.0,
        "capacity_bph": 72000, "max_speed_ms": 0.009536, "min_speed_ms": 0.002861,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1992.62,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 5.0, "discharge_temp_c": 23.63, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "999 - Boil-out": {
        "id": 26, "product_no": "999", "name": "Boil-out",
        "setpoint_pu": 1.0, "lowest_pu_allowed": 0.0, "low_alarm_pu": 0.0, "high_alarm_pu": 100.0,
        "capacity_bph": 0, "max_speed_ms": 0.0, "min_speed_ms": 0.0,
        "diameter_m": 0.06, "liquid_weight_kg": 0.5, "container_weight_kg": 0.25,
        "heat_capacity_jk": 2000.0,
        "avg_heat_up_coeff": 0.0, "avg_heat_down_coeff": 0.0, "avg_heat_gap_coeff": 0.0,
        "infeed_temp_c": 4.0, "discharge_temp_c": 0.0, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
}

# ---------------------------------------------------------------------------
# 2. Funciones del Gemelo Digital (Síntesis, Simulación Forward e Inversa)
# ---------------------------------------------------------------------------
def synthesize_container_recipe(
    name: str,
    volume_ml: float,
    diameter_mm: float,
    container_weight_g: float,
    material: str,
    target_pu: float,
    capacity_bph: int,
    belt_width_m: float = 2.4,
    packing_efficiency: float = 0.82,
    infeed_temp_c: float = 4.0,
    max_discharge_temp_c: float = 31.0,
    min_pickup_temp_c: float = 50.8,
) -> dict:
    props = MATERIAL_PROPS[material]
    v_liq_m3 = volume_ml * 1e-6
    m_liq_kg = volume_ml * 1e-3 * 1.005
    m_env_kg = container_weight_g * 1e-3
    d_m = max(diameter_mm * 1e-3, 1e-3)

    h_m = (4.0 * v_liq_m3 / (np.pi * d_m**2)) * 1.08
    area_eff_m2 = np.pi * d_m * h_m + 0.5 * np.pi * (d_m**2)

    heat_capacity_jk = m_liq_kg * CP_BEER + m_env_kg * props["cp"]
    k_up = (props["u_up"] * area_eff_m2) / heat_capacity_jk
    k_down = (props["u_down"] * area_eff_m2) / heat_capacity_jk
    k_gap = (props["u_gap"] * area_eff_m2) / heat_capacity_jk

    area_footprint_m2 = (d_m**2) / max(packing_efficiency, 0.1)
    containers_per_m = max(belt_width_m / area_footprint_m2, 1.0)
    speed_ms = (capacity_bph / 3600.0) / containers_per_m

    return {
        "id": 99,
        "product_no": "GEN",
        "name": name,
        "setpoint_pu": float(target_pu),
        "lowest_pu_allowed": round(target_pu * 0.94, 2),
        "low_alarm_pu": round(target_pu * 0.92, 2),
        "high_alarm_pu": round(target_pu * 2.5, 2),
        "capacity_bph": int(capacity_bph),
        "max_speed_ms": round(speed_ms, 6),
        "min_speed_ms": round(speed_ms * 0.30, 6),
        "diameter_m": round(d_m, 5),
        "liquid_weight_kg": round(m_liq_kg, 4),
        "container_weight_kg": round(m_env_kg, 4),
        "heat_capacity_jk": round(heat_capacity_jk, 4),
        "avg_heat_up_coeff": round(k_up, 6),
        "avg_heat_down_coeff": round(k_down, 6),
        "avg_heat_gap_coeff": round(k_gap, 6),
        "infeed_temp_c": float(infeed_temp_c),
        "discharge_temp_c": float(max_discharge_temp_c),
        "min_temp_pu_pickup_c": float(min_pickup_temp_c),
        "past_par_x": 60.0,
        "past_par_z": 6.946803,
    }


def simulate_tunnel(
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    rec: dict,
    dx_m: float = 0.05,
):
    dt_sec = dx_m / max(speed_ms, 1e-5)
    t_prod = float(rec["infeed_temp_c"])
    pu_acc = 0.0
    pos_m = 0.0
    x_list, t_list, pu_list, z_list = [], [], [], []

    for idx, (z_temp, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        steps = max(1, int(round(z_len / dx_m)))
        step_len = z_len / steps
        step_dt = step_len / max(speed_ms, 1e-5)
        for _ in range(steps):
            k = rec["avg_heat_up_coeff"] if z_temp >= t_prod else rec["avg_heat_down_coeff"]
            t_prod = t_prod + (z_temp - t_prod) * (1.0 - np.exp(-k * step_dt))
            if t_prod >= rec["min_temp_pu_pickup_c"]:
                pu_acc += (step_dt / 60.0) * (
                    10.0 ** ((t_prod - rec["past_par_x"]) / rec["past_par_z"])
                )
            pos_m += step_len
            x_list.append(pos_m)
            t_list.append(t_prod)
            pu_list.append(pu_acc)
            z_list.append(f"Z{idx}")

    df_prof = pd.DataFrame({
        "Distancia (m)": np.round(x_list, 2),
        "Zona": z_list,
        "Temp. Producto (°C)": np.round(t_list, 2),
        "UP Acumuladas": np.round(pu_list, 2),
    })
    return df_prof, float(pu_acc), float(t_prod), float(np.max(t_list))


def optimize_zone_setpoints(
    rec: dict,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    base_temps: np.ndarray,
    past_indices: list[int],
    cool_indices: list[int],
    max_peak_c: float = 63.5,
) -> np.ndarray:
    opt_idx = past_indices + cool_indices
    x0 = base_temps[opt_idx].copy()
    bounds = [(49.0, 74.0) for _ in past_indices] + [(18.0, 45.0) for _ in cool_indices]

    def loss_fn(x):
        cand = base_temps.copy()
        cand[opt_idx] = x
        df_p, pu_f, t_out, t_peak = simulate_tunnel(cand, zone_lengths_m, speed_ms, rec)
        err_pu = 12.0 * (pu_f - rec["setpoint_pu"]) ** 2
        err_out = 5.0 * max(0.0, t_out - rec["discharge_temp_c"]) ** 2
        err_peak = 25.0 * max(0.0, t_peak - max_peak_c) ** 2
        smooth = 0.05 * float(np.sum(np.diff(cand) ** 2))
        return err_pu + err_out + err_peak + smooth

    res = minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds)
    out_temps = base_temps.copy()
    out_temps[opt_idx] = np.round(res.x, 1)
    return out_temps


# ---------------------------------------------------------------------------
# 3. Interfaz principal en Streamlit
# ---------------------------------------------------------------------------
st.title("Simulador Predictivo - Pasteurizador de Cerveza")
st.caption("Modelo híbrido configurado con parámetros termodinámicos y gráficos personalizados de alta precisión.")

if "custom_recipes" not in st.session_state:
    st.session_state.custom_recipes = {}

with st.sidebar:
    st.header("Parámetros de equipo")
    modo = st.radio(
        "Modo de operación",
        ["Receta de Base de Datos", "Generador de Nueva Receta"],
    )

    n_zones = st.selectbox("Número de Cámaras / Zonas", [9, 10, 11, 12], index=2)
    total_len = st.number_input("Longitud Total del Túnel (m)", min_value=10.0, max_value=45.0, value=22.0, step=0.5)
    belt_width = st.slider("Ancho Útil del Pasteurizador (m)", min_value=1.5, max_value=6.0, value=4.5, step=0.1)

    all_catalog = {**RECIPES_KRONES_DB, **st.session_state.custom_recipes}

    if modo == "Receta de Base de Datos":
        receta_key = st.selectbox("Receta (tabProduct)", list(all_catalog.keys()))
        receta_activa = all_catalog[receta_key].copy()
    else:
        st.subheader("Síntesis de Nuevo Envase")
        new_name = st.text_input("Nombre de nueva receta", value="330ml Sleek Can - 12 PU")
        material_sel = st.selectbox("Material", list(MATERIAL_PROPS.keys()))
        vol_ml = st.number_input("Volumen neto (ml)", min_value=150.0, max_value=1500.0, value=330.0, step=5.0)
        diam_mm = st.number_input("Diámetro envase (mm)", min_value=45.0, max_value=120.0, value=57.8, step=0.5)
        cont_g = st.number_input("Peso envase vacío (g)", min_value=5.0, max_value=900.0, value=10.5, step=0.5)
        bph_new = st.number_input("Cadencia objetivo (Bph)", min_value=5000, max_value=120000, value=85000, step=1000)
        pu_new = st.number_input("UP objetivo", min_value=1.0, max_value=80.0, value=12.0, step=0.5)
        t_out_new = st.number_input("Temp. descarga máx. (°C)", min_value=15.0, max_value=45.0, value=29.0, step=0.5)

        receta_activa = synthesize_container_recipe(
            name=new_name,
            volume_ml=vol_ml,
            diameter_mm=diam_mm,
            container_weight_g=cont_g,
            material=material_sel,
            target_pu=pu_new,
            capacity_bph=int(bph_new),
            belt_width_m=belt_width,
            max_discharge_temp_c=t_out_new,
        )
        if st.button("Guardar en catálogo de sesión"):
            st.session_state.custom_recipes[f"GEN - {new_name}"] = receta_activa
            st.success("Receta guardada en la sesión actual.")

    default_speed = receta_activa["max_speed_ms"] if receta_activa["max_speed_ms"] > 0 else 0.008
    speed_ms = st.slider(
        "Velocidad de cinta (m/s)",
        min_value=0.001,
        max_value=0.020,
        value=float(np.clip(default_speed, 0.001, 0.020)),
        step=0.0005,
        format="%.4f",
    )

zone_lengths = np.full(n_zones, total_len / n_zones)
base_profile = np.linspace(29.0, 62.5, max(1, n_zones // 2 + 1))
cool_profile = np.linspace(55.0, 24.0, max(1, n_zones - len(base_profile)))
init_temps = np.concatenate([base_profile, cool_profile])[:n_zones]
if len(init_temps) < n_zones:
    init_temps = np.pad(init_temps, (0, n_zones - len(init_temps)), constant_values=25.0)

st.subheader("Variables Operativas: Setpoints de Temperatura por Cámara")
cols_per_row = 6
zone_temps = []
for start_i in range(0, n_zones, cols_per_row):
    row_cols = st.columns(cols_per_row)
    for j in range(cols_per_row):
        idx = start_i + j
        if idx < n_zones:
            with row_cols[j]:
                val = st.number_input(
                    f"Cámara {idx + 1} (°C)",
                    min_value=10.0,
                    max_value=95.0,
                    value=float(np.round(init_temps[idx], 1)),
                    step=0.5,
                    key=f"z_sp_{idx}",
                )
                zone_temps.append(val)

zone_temps_arr = np.array(zone_temps, dtype=float)

past_idx = [i for i in range(1, max(2, n_zones - 2))]
cool_idx = [i for i in range(max(2, n_zones - 2), n_zones)]

if st.button("Auto-optimizar Setpoints para UP Objetivo"):
    opt_arr = optimize_zone_setpoints(
        receta_activa, zone_lengths, speed_ms, zone_temps_arr, past_idx, cool_idx
    )
    for i, v in enumerate(opt_arr):
        st.session_state[f"z_sp_{i}"] = float(v)
    st.rerun()

df_prof, pu_final, t_discharge, t_peak = simulate_tunnel(
    zone_temps_arr, zone_lengths, speed_ms, receta_activa
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("UP Predichas", f"{pu_final:.2f}", delta=f"Obj: {receta_activa['setpoint_pu']:.1f}")
m2.metric("Temp. Descarga (°C)", f"{t_discharge:.2f}", delta=f"Lím: {receta_activa['discharge_temp_c']:.1f}")
m3.metric("Temp. Pico Producto (°C)", f"{t_peak:.2f}")
m4.metric("Capacidad Calorífica (J/K)", f"{receta_activa['heat_capacity_jk']:.1f}")
