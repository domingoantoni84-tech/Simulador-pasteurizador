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

CP_BEER = 4180.0  # J/(kg·K)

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
    "Aluminio (Lata)": {
        "key": "can",
        "cp": 900.0,
        "u_up": 515.0,
        "u_down": 485.0,
        "u_gap": 200.0,
    },
    "Vidrio (Botella)": {
        "key": "bottle",
        "cp": 840.0,
        "u_up": 240.0,
        "u_down": 225.0,
        "u_gap": 115.0,
    },
}

RECIPES_KRONES_DB = {
    "001 - 354ml Can - 30 PU, 90000 Bph CS": 
    {
        "id": 1, "product_no": "001", "name": "354ml Can - 30 PU, 90000 Bph CS",
        "setpoint_pu": 30.0, "lowest_pu_allowed": 26.0, "low_alarm_pu": 25.8, "high_alarm_pu": 96.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "002 - 354ml Can - 10 PU, 90000 Bph CS": 
    {
        "id": 2, "product_no": "002", "name": "354ml Can - 10 PU, 90000 Bph CS",
        "setpoint_pu": 12.2, "lowest_pu_allowed": 10.4, "low_alarm_pu": 10.2, "high_alarm_pu": 30.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "003 - 354ml Can - 5 PU, 90000 Bph CS": 
    {
        "id": 3, "product_no": "003", "name": "354ml Can - 5 PU, 90000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "004 - 354ml Can - 8 PU - BUD, 90000 Bph CS": 
    {
        "id": 4, "product_no": "004", "name": "354ml Can - 8 PU - BUD, 90000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 20.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "005 - 354ml Can - 15 PU - Stella, 90000 Bph CS": 
    {
        "id": 5, "product_no": "005", "name": "354ml Can - 15 PU - Stella, 90000 Bph CS",
        "setpoint_pu": 16.9, "lowest_pu_allowed": 15.6, "low_alarm_pu": 15.4, "high_alarm_pu": 46.0,
        "capacity_bph": 90000, "max_speed_ms": 0.011963, "min_speed_ms": 0.003589,
        "diameter_m": 0.06612, "liquid_weight_kg": 0.354, "container_weight_kg": 0.0115,
        "heat_capacity_jk": 1492.2285,
        "avg_heat_up_coeff": 0.007509, "avg_heat_down_coeff": 0.008056, "avg_heat_gap_coeff": 0.002877,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "006 - 473ml Can - 34 PU, 79000 Bph CS": 
    {
        "id": 6, "product_no": "006", "name": "473ml Can - 34 PU, 79000 Bph CS",
        "setpoint_pu": 35.0, "lowest_pu_allowed": 34.5, "low_alarm_pu": 34.2, "high_alarm_pu": 96.0,
        "capacity_bph": 79000, "max_speed_ms": 0.01047, "min_speed_ms": 0.003276,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 5200.62,
        "avg_heat_up_coeff": 0.0065, "avg_heat_down_coeff": 0.0064, "avg_heat_gap_coeff": 0.0015,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "007 - 473ml Can - Min 14 PU, 83000 Bph CS": 
    {
        "id": 7, "product_no": "007", "name": "473ml Can - Min 14 PU, 83000 Bph CS",
        "setpoint_pu": 14.6, "lowest_pu_allowed": 12.4, "low_alarm_pu": 12.2, "high_alarm_pu": 39.0,
        "capacity_bph": 83000, "max_speed_ms": 0.011, "min_speed_ms": 0.003296,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1992.62,
        "avg_heat_up_coeff": 0.006501, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "008 - 473ml Can - 5 PU, 79000 Bph CS": 
    {
        "id": 8, "product_no": "008", "name": "473ml Can - 5 PU, 79000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 79000, "max_speed_ms": 0.01047, "min_speed_ms": 0.003276,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1992.62,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "010 - 473ml Can - Min 15 PU - Stella, 83000 Bph CS": 
    {
        "id": 10, "product_no": "010", "name": "473ml Can - Min 15 PU - Stella, 83000 Bph CS",
        "setpoint_pu": 17.9, "lowest_pu_allowed": 15.6, "low_alarm_pu": 15.4, "high_alarm_pu": 46.0,
        "capacity_bph": 83000, "max_speed_ms": 0.011, "min_speed_ms": 0.003296,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 1992.62,
        "avg_heat_up_coeff": 0.008016, "avg_heat_down_coeff": 0.006618, "avg_heat_gap_coeff": 0.003004,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "011 - 710ml Can - 30 PU, 60000 Bph CS": 
    {
        "id": 11, "product_no": "011", "name": "710ml Can - 30 PU, 60000 Bph CS",
        "setpoint_pu": 30.0, "lowest_pu_allowed": 26.0, "low_alarm_pu": 25.8, "high_alarm_pu": 96.0,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.762,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "012 - 710ml Can - 10 PU, 60000 Bph CS": 
    {
        "id": 12, "product_no": "012", "name": "710ml Can - 10 PU, 60000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 25.0,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "013 - 710ml Can - 5 PU, 60000 Bph CS": 
    {
        "id": 13, "product_no": "013", "name": "710ml Can - 5 PU, 60000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "014 - 710ml Can - 8 PU - BUD, 60000 Bph CS": 
    {
        "id": 14, "product_no": "014", "name": "710ml Can - 8 PU - BUD, 60000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 20.0,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "015 - 710ml Can - 15 PU - Stella, 60000 Bph CS": 
    {
        "id": 15, "product_no": "015", "name": "710ml Can - 15 PU - Stella, 60000 Bph CS",
        "setpoint_pu": 15.9, "lowest_pu_allowed": 15.0, "low_alarm_pu": 14.7, "high_alarm_pu": 37.5,
        "capacity_bph": 60000, "max_speed_ms": 0.009909, "min_speed_ms": 0.002973,
        "diameter_m": 0.0737, "liquid_weight_kg": 0.71, "container_weight_kg": 0.034,
        "heat_capacity_jk": 3002.8,
        "avg_heat_up_coeff": 0.006034, "avg_heat_down_coeff": 0.005872, "avg_heat_gap_coeff": 0.002976,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "016 - 473ml Bottle - 30 PU, 79000 Bph CS": 
    {
        "id": 16, "product_no": "016", "name": "473ml Bottle - 30 PU, 79000 Bph CS",
        "setpoint_pu": 28.0, "lowest_pu_allowed": 26.6, "low_alarm_pu": 27.0, "high_alarm_pu": 79.5,
        "capacity_bph": 79000, "max_speed_ms": 0.01047, "min_speed_ms": 0.003276,
        "diameter_m": 0.066, "liquid_weight_kg": 0.473, "container_weight_kg": 0.014,
        "heat_capacity_jk": 4992.62,
        "avg_heat_up_coeff": 0.007, "avg_heat_down_coeff": 0.0065, "avg_heat_gap_coeff": 0.002,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 55.0,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "017 - 355ml Bottle - 10 PU, 85000 Bph CS": 
    {
        "id": 17, "product_no": "017", "name": "355ml Bottle - 10 PU, 85000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 30.0,
        "capacity_bph": 85000, "max_speed_ms": 0.009871, "min_speed_ms": 0.002961,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "018 - 355ml Bottle - 5 PU, 90000 Bph CS": 
    {
        "id": 18, "product_no": "018", "name": "355ml Bottle - 5 PU, 90000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 90000, "max_speed_ms": 0.010451, "min_speed_ms": 0.003135,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "019 - 355ml Bottle - 8 PU - BUD, 53000 Bph CS": 
    {
        "id": 19, "product_no": "019", "name": "355ml Bottle - 8 PU - BUD, 53000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 87.5,
        "capacity_bph": 53000, "max_speed_ms": 0.006155, "min_speed_ms": 0.001846,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "020 - 355ml Bottle - 15 PU - Stella, 52000 Bph CS": 
    {
        "id": 20, "product_no": "020", "name": "355ml Bottle - 15 PU - Stella, 52000 Bph CS",
        "setpoint_pu": 15.9, "lowest_pu_allowed": 15.0, "low_alarm_pu": 14.7, "high_alarm_pu": 87.5,
        "capacity_bph": 52000, "max_speed_ms": 0.006038, "min_speed_ms": 0.001812,
        "diameter_m": 0.0618, "liquid_weight_kg": 0.355, "container_weight_kg": 0.236,
        "heat_capacity_jk": 1733.004,
        "avg_heat_up_coeff": 0.004083, "avg_heat_down_coeff": 0.00383, "avg_heat_gap_coeff": 0.001978,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "021 - 975ml Bottle - 30 PU, 21000 Bph CS": 
    {
        "id": 21, "product_no": "021", "name": "975ml Bottle - 30 PU, 21000 Bph CS",
        "setpoint_pu": 30.0, "lowest_pu_allowed": 26.0, "low_alarm_pu": 25.8, "high_alarm_pu": 96.0,
        "capacity_bph": 21000, "max_speed_ms": 0.004877, "min_speed_ms": 0.001463,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "022 - 975ml Bottle - 10 PU, 24000 Bph CS": 
    {
        "id": 22, "product_no": "022", "name": "975ml Bottle - 10 PU, 24000 Bph CS",
        "setpoint_pu": 10.6, "lowest_pu_allowed": 10.0, "low_alarm_pu": 9.8, "high_alarm_pu": 25.0,
        "capacity_bph": 24000, "max_speed_ms": 0.005574, "min_speed_ms": 0.001672,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "023 - 975ml Bottle - 5 PU, 27000 Bph CS": 
    {
        "id": 23, "product_no": "023", "name": "975ml Bottle - 5 PU, 27000 Bph CS",
        "setpoint_pu": 5.3, "lowest_pu_allowed": 5.0, "low_alarm_pu": 4.9, "high_alarm_pu": 12.5,
        "capacity_bph": 27000, "max_speed_ms": 0.006271, "min_speed_ms": 0.001881,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "024 - 975ml Bottle - 8 PU - BUD, 24000 Bph CS": 
    {
        "id": 24, "product_no": "024", "name": "975ml Bottle - 8 PU - BUD, 24000 Bph CS",
        "setpoint_pu": 8.5, "lowest_pu_allowed": 8.0, "low_alarm_pu": 7.8, "high_alarm_pu": 20.0,
        "capacity_bph": 24000, "max_speed_ms": 0.005574, "min_speed_ms": 0.001672,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 29.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0, "past_par_z": 6.946803,
    },
    "025 - 975ml Bottle - 15 PU - Stella, 23000 Bph CS": 
    {
        "id": 25, "product_no": "025", "name": "975ml Bottle - 15 PU - Stella, 23000 Bph CS",
        "setpoint_pu": 15.9, "lowest_pu_allowed": 15.0, "low_alarm_pu": 14.7, "high_alarm_pu": 37.5,
        "capacity_bph": 23000, "max_speed_ms": 0.005342, "min_speed_ms": 0.001603,
        "diameter_m": 0.0874, "liquid_weight_kg": 0.975, "container_weight_kg": 0.669,
        "heat_capacity_jk": 4781.4585,
        "avg_heat_up_coeff": 0.001989, "avg_heat_down_coeff": 0.001798, "avg_heat_gap_coeff": 0.000945,
        "infeed_temp_c": 5.0, "discharge_temp_c": 31.6, "min_temp_pu_pickup_c": 50.8,
        "past_par_x": 60.0,
