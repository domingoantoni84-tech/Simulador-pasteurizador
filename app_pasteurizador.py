import json
import altair as alt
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
    "Aluminio (Lata)": {"key": "can", "cp": 900.0, "u_up": 515.0, "u_down": 485.0, "u_gap": 200.0},
    "Vidrio (Botella)": {"key": "bottle", "cp": 840.0, "u_up": 240.0, "u_down": 225.0, "u_gap": 115.0},
}

_RAW_DB = json.loads("""[
  {"key":"001 - 354ml Can - 30 PU, 90000 Bph CS","id":1,"product_no":"001","name":"354ml Can - 30 PU, 90000 Bph CS","setpoint_pu":30.0,"lowest_pu_allowed":26.0,"low_alarm_pu":25.8,"high_alarm_pu":96.0,"capacity_bph":90000,"max_speed_ms":0.011963,"min_speed_ms":0.003589,"diameter_m":0.06612,"liquid_weight_kg":0.354,"container_weight_kg":0.0115,"heat_capacity_jk":1492.2285,"avg_heat_up_coeff":0.007509,"avg_heat_down_coeff":0.008056,"avg_heat_gap_coeff":0.002877,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[30.0,42.0,55.0,63.0,64.0,63.5,56.0,43.0,32.0,27.0,24.0]},
  {"key":"002 - 354ml Can - 10 PU, 90000 Bph CS","id":2,"product_no":"002","name":"354ml Can - 10 PU, 90000 Bph CS","setpoint_pu":12.2,"lowest_pu_allowed":10.4,"low_alarm_pu":10.2,"high_alarm_pu":30.0,"capacity_bph":90000,"max_speed_ms":0.011963,"min_speed_ms":0.003589,"diameter_m":0.06612,"liquid_weight_kg":0.354,"container_weight_kg":0.0115,"heat_capacity_jk":1492.2285,"avg_heat_up_coeff":0.007509,"avg_heat_down_coeff":0.008056,"avg_heat_gap_coeff":0.002877,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,36.0,48.0,59.0,61.0,60.5,52.0,40.0,31.0,26.0,24.0]},
  {"key":"003 - 354ml Can - 5 PU, 90000 Bph CS","id":3,"product_no":"003","name":"354ml Can - 5 PU, 90000 Bph CS","setpoint_pu":5.3,"lowest_pu_allowed":5.0,"low_alarm_pu":4.9,"high_alarm_pu":12.5,"capacity_bph":90000,"max_speed_ms":0.011963,"min_speed_ms":0.003589,"diameter_m":0.06612,"liquid_weight_kg":0.354,"container_weight_kg":0.0115,"heat_capacity_jk":1492.2285,"avg_heat_up_coeff":0.007509,"avg_heat_down_coeff":0.008056,"avg_heat_gap_coeff":0.002877,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[28.0,34.0,45.0,56.5,59.0,58.0,48.0,38.0,30.0,26.0,24.0]},
  {"key":"004 - 354ml Can - 8 PU - BUD, 90000 Bph CS","id":4,"product_no":"004","name":"354ml Can - 8 PU - BUD, 90000 Bph CS","setpoint_pu":8.5,"lowest_pu_allowed":8.0,"low_alarm_pu":7.8,"high_alarm_pu":20.0,"capacity_bph":90000,"max_speed_ms":0.011963,"min_speed_ms":0.003589,"diameter_m":0.06612,"liquid_weight_kg":0.354,"container_weight_kg":0.0115,"heat_capacity_jk":1492.2285,"avg_heat_up_coeff":0.007509,"avg_heat_down_coeff":0.008056,"avg_heat_gap_coeff":0.002877,"infeed_temp_c":5.0,"discharge_temp_c":29.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,35.0,47.0,58.0,60.0,59.5,50.0,39.0,30.5,25.0,23.0]},
  {"key":"005 - 354ml Can - 15 PU - Stella, 90000 Bph CS","id":5,"product_no":"005","name":"354ml Can - 15 PU - Stella, 90000 Bph CS","setpoint_pu":16.9,"lowest_pu_allowed":15.6,"low_alarm_pu":15.4,"high_alarm_pu":46.0,"capacity_bph":90000,"max_speed_ms":0.011963,"min_speed_ms":0.003589,"diameter_m":0.06612,"liquid_weight_kg":0.354,"container_weight_kg":0.0115,"heat_capacity_jk":1492.2285,"avg_heat_up_coeff":0.007509,"avg_heat_down_coeff":0.008056,"avg_heat_gap_coeff":0.002877,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.5,38.0,51.0,60.5,62.0,61.5,53.0,41.0,31.5,26.5,24.0]},
  {"key":"006 - 473ml Can - 34 PU, 79000 Bph CS","id":6,"product_no":"006","name":"473ml Can - 34 PU, 79000 Bph CS","setpoint_pu":35.0,"lowest_pu_allowed":34.5,"low_alarm_pu":34.2,"high_alarm_pu":96.0,"capacity_bph":79000,"max_speed_ms":0.01047,"min_speed_ms":0.003276,"diameter_m":0.066,"liquid_weight_kg":0.473,"container_weight_kg":0.014,"heat_capacity_jk":5200.62,"avg_heat_up_coeff":0.0065,"avg_heat_down_coeff":0.0064,"avg_heat_gap_coeff":0.0015,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":55.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[30.0,44.0,57.0,64.0,65.0,64.5,57.0,44.0,32.0,27.0,24.0]},
  {"key":"007 - 473ml Can - Min 14 PU, 83000 Bph CS","id":7,"product_no":"007","name":"473ml Can - Min 14 PU, 83000 Bph CS","setpoint_pu":14.6,"lowest_pu_allowed":12.4,"low_alarm_pu":12.2,"high_alarm_pu":39.0,"capacity_bph":83000,"max_speed_ms":0.011,"min_speed_ms":0.003296,"diameter_m":0.066,"liquid_weight_kg":0.473,"container_weight_kg":0.014,"heat_capacity_jk":1992.62,"avg_heat_up_coeff":0.006501,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":55.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,38.0,51.0,60.5,62.0,61.5,53.0,41.0,31.5,26.5,24.0]},
  {"key":"008 - 473ml Can - 5 PU, 79000 Bph CS","id":8,"product_no":"008","name":"473ml Can - 5 PU, 79000 Bph CS","setpoint_pu":5.3,"lowest_pu_allowed":5.0,"low_alarm_pu":4.9,"high_alarm_pu":12.5,"capacity_bph":79000,"max_speed_ms":0.01047,"min_speed_ms":0.003276,"diameter_m":0.066,"liquid_weight_kg":0.473,"container_weight_kg":0.014,"heat_capacity_jk":1992.62,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[28.0,34.0,45.0,56.5,58.5,57.5,48.0,38.0,30.0,26.0,24.0]},
  {"key":"010 - 473ml Can - Min 15 PU - Stella, 83000 Bph CS","id":10,"product_no":"010","name":"473ml Can - Min 15 PU - Stella, 83000 Bph CS","setpoint_pu":17.9,"lowest_pu_allowed":15.6,"low_alarm_pu":15.4,"high_alarm_pu":46.0,"capacity_bph":83000,"max_speed_ms":0.011,"min_speed_ms":0.003296,"diameter_m":0.066,"liquid_weight_kg":0.473,"container_weight_kg":0.014,"heat_capacity_jk":1992.62,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.5,39.0,52.0,61.0,62.5,62.0,53.5,41.5,31.5,26.5,24.0]},
  {"key":"011 - 710ml Can - 30 PU, 60000 Bph CS","id":11,"product_no":"011","name":"710ml Can - 30 PU, 60000 Bph CS","setpoint_pu":30.0,"lowest_pu_allowed":26.0,"low_alarm_pu":25.8,"high_alarm_pu":96.0,"capacity_bph":60000,"max_speed_ms":0.009909,"min_speed_ms":0.002973,"diameter_m":0.0737,"liquid_weight_kg":0.71,"container_weight_kg":0.034,"heat_capacity_jk":3002.762,"avg_heat_up_coeff":0.006034,"avg_heat_down_coeff":0.005872,"avg_heat_gap_coeff":0.002976,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[30.0,43.0,56.0,63.5,64.5,64.0,56.5,43.0,32.0,27.0,24.0]},
  {"key":"012 - 710ml Can - 10 PU, 60000 Bph CS","id":12,"product_no":"012","name":"710ml Can - 10 PU, 60000 Bph CS","setpoint_pu":10.6,"lowest_pu_allowed":10.0,"low_alarm_pu":9.8,"high_alarm_pu":25.0,"capacity_bph":60000,"max_speed_ms":0.009909,"min_speed_ms":0.002973,"diameter_m":0.0737,"liquid_weight_kg":0.71,"container_weight_kg":0.034,"heat_capacity_jk":3002.8,"avg_heat_up_coeff":0.006034,"avg_heat_down_coeff":0.005872,"avg_heat_gap_coeff":0.002976,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,36.5,49.0,59.5,61.0,60.5,52.0,40.0,31.0,26.0,24.0]},
  {"key":"013 - 710ml Can - 5 PU, 60000 Bph CS","id":13,"product_no":"013","name":"710ml Can - 5 PU, 60000 Bph CS","setpoint_pu":5.3,"lowest_pu_allowed":5.0,"low_alarm_pu":4.9,"high_alarm_pu":12.5,"capacity_bph":60000,"max_speed_ms":0.009909,"min_speed_ms":0.002973,"diameter_m":0.0737,"liquid_weight_kg":0.71,"container_weight_kg":0.034,"heat_capacity_jk":3002.8,"avg_heat_up_coeff":0.006034,"avg_heat_down_coeff":0.005872,"avg_heat_gap_coeff":0.002976,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[28.0,34.0,45.0,56.5,58.5,57.5,48.0,38.0,30.0,26.0,24.0]},
  {"key":"014 - 710ml Can - 8 PU - BUD, 60000 Bph CS","id":14,"product_no":"014","name":"710ml Can - 8 PU - BUD, 60000 Bph CS","setpoint_pu":8.5,"lowest_pu_allowed":8.0,"low_alarm_pu":7.8,"high_alarm_pu":20.0,"capacity_bph":60000,"max_speed_ms":0.009909,"min_speed_ms":0.002973,"diameter_m":0.0737,"liquid_weight_kg":0.71,"container_weight_kg":0.034,"heat_capacity_jk":3002.8,"avg_heat_up_coeff":0.006034,"avg_heat_down_coeff":0.005872,"avg_heat_gap_coeff":0.002976,"infeed_temp_c":5.0,"discharge_temp_c":29.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,35.5,47.5,58.5,60.0,59.5,50.5,39.0,30.5,25.0,23.0]},
  {"key":"015 - 710ml Can - 15 PU - Stella, 60000 Bph CS","id":15,"product_no":"015","name":"710ml Can - 15 PU - Stella, 60000 Bph CS","setpoint_pu":15.9,"lowest_pu_allowed":15.0,"low_alarm_pu":14.7,"high_alarm_pu":37.5,"capacity_bph":60000,"max_speed_ms":0.009909,"min_speed_ms":0.002973,"diameter_m":0.0737,"liquid_weight_kg":0.71,"container_weight_kg":0.034,"heat_capacity_jk":3002.8,"avg_heat_up_coeff":0.006034,"avg_heat_down_coeff":0.005872,"avg_heat_gap_coeff":0.002976,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.5,38.5,51.5,61.0,62.5,62.0,53.0,41.0,31.5,26.5,24.0]},
  {"key":"016 - 473ml Bottle - 30 PU, 79000 Bph CS","id":16,"product_no":"016","name":"473ml Bottle - 30 PU, 79000 Bph CS","setpoint_pu":28.0,"lowest_pu_allowed":26.6,"low_alarm_pu":27.0,"high_alarm_pu":79.5,"capacity_bph":79000,"max_speed_ms":0.01047,"min_speed_ms":0.003276,"diameter_m":0.066,"liquid_weight_kg":0.473,"container_weight_kg":0.014,"heat_capacity_jk":4992.62,"avg_heat_up_coeff":0.007,"avg_heat_down_coeff":0.0065,"avg_heat_gap_coeff":0.002,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":55.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[30.0,44.0,57.0,64.0,65.0,64.5,57.0,44.0,32.0,27.0,24.0]},
  {"key":"017 - 355ml Bottle - 10 PU, 85000 Bph CS","id":17,"product_no":"017","name":"355ml Bottle - 10 PU, 85000 Bph CS","setpoint_pu":10.6,"lowest_pu_allowed":10.0,"low_alarm_pu":9.8,"high_alarm_pu":30.0,"capacity_bph":85000,"max_speed_ms":0.009871,"min_speed_ms":0.002961,"diameter_m":0.0618,"liquid_weight_kg":0.355,"container_weight_kg":0.236,"heat_capacity_jk":1733.004,"avg_heat_up_coeff":0.004083,"avg_heat_down_coeff":0.00383,"avg_heat_gap_coeff":0.001978,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.5,39.0,52.0,61.5,63.0,62.5,54.0,41.5,31.5,26.5,24.0]},
  {"key":"018 - 355ml Bottle - 5 PU, 90000 Bph CS","id":18,"product_no":"018","name":"355ml Bottle - 5 PU, 90000 Bph CS","setpoint_pu":5.3,"lowest_pu_allowed":5.0,"low_alarm_pu":4.9,"high_alarm_pu":12.5,"capacity_bph":90000,"max_speed_ms":0.010451,"min_speed_ms":0.003135,"diameter_m":0.0618,"liquid_weight_kg":0.355,"container_weight_kg":0.236,"heat_capacity_jk":1733.004,"avg_heat_up_coeff":0.004083,"avg_heat_down_coeff":0.00383,"avg_heat_gap_coeff":0.001978,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[28.5,35.0,47.0,58.0,60.0,59.0,49.5,39.0,30.5,26.0,24.0]},
  {"key":"019 - 355ml Bottle - 8 PU - BUD, 53000 Bph CS","id":19,"product_no":"019","name":"355ml Bottle - 8 PU - BUD, 53000 Bph CS","setpoint_pu":8.5,"lowest_pu_allowed":8.0,"low_alarm_pu":7.8,"high_alarm_pu":87.5,"capacity_bph":53000,"max_speed_ms":0.006155,"min_speed_ms":0.001846,"diameter_m":0.0618,"liquid_weight_kg":0.355,"container_weight_kg":0.236,"heat_capacity_jk":1733.004,"avg_heat_up_coeff":0.004083,"avg_heat_down_coeff":0.00383,"avg_heat_gap_coeff":0.001978,"infeed_temp_c":5.0,"discharge_temp_c":29.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,36.5,48.5,59.0,60.5,60.0,51.0,39.5,30.5,25.0,23.0]},
  {"key":"020 - 355ml Bottle - 15 PU - Stella, 52000 Bph CS","id":20,"product_no":"020","name":"355ml Bottle - 15 PU - Stella, 52000 Bph CS","setpoint_pu":15.9,"lowest_pu_allowed":15.0,"low_alarm_pu":14.7,"high_alarm_pu":87.5,"capacity_bph":52000,"max_speed_ms":0.006038,"min_speed_ms":0.001812,"diameter_m":0.0618,"liquid_weight_kg":0.355,"container_weight_kg":0.236,"heat_capacity_jk":1733.004,"avg_heat_up_coeff":0.004083,"avg_heat_down_coeff":0.00383,"avg_heat_gap_coeff":0.001978,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.5,40.5,53.5,62.0,63.5,63.0,54.5,42.0,31.5,26.5,24.0]},
  {"key":"021 - 975ml Bottle - 30 PU, 21000 Bph CS","id":21,"product_no":"021","name":"975ml Bottle - 30 PU, 21000 Bph CS","setpoint_pu":30.0,"lowest_pu_allowed":26.0,"low_alarm_pu":25.8,"high_alarm_pu":96.0,"capacity_bph":21000,"max_speed_ms":0.004877,"min_speed_ms":0.001463,"diameter_m":0.0874,"liquid_weight_kg":0.975,"container_weight_kg":0.669,"heat_capacity_jk":4781.4585,"avg_heat_up_coeff":0.001989,"avg_heat_down_coeff":0.001798,"avg_heat_gap_coeff":0.000945,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[30.0,45.0,58.0,64.5,65.5,65.0,57.5,44.0,32.0,27.0,24.0]},
  {"key":"022 - 975ml Bottle - 10 PU, 24000 Bph CS","id":22,"product_no":"022","name":"975ml Bottle - 10 PU, 24000 Bph CS","setpoint_pu":10.6,"lowest_pu_allowed":10.0,"low_alarm_pu":9.8,"high_alarm_pu":25.0,"capacity_bph":24000,"max_speed_ms":0.005574,"min_speed_ms":0.001672,"diameter_m":0.0874,"liquid_weight_kg":0.975,"container_weight_kg":0.669,"heat_capacity_jk":4781.4585,"avg_heat_up_coeff":0.001989,"avg_heat_down_coeff":0.001798,"avg_heat_gap_coeff":0.000945,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,39.5,52.5,61.5,63.0,62.5,54.0,41.5,31.5,26.5,24.0]},
  {"key":"023 - 975ml Bottle - 5 PU, 27000 Bph CS","id":23,"product_no":"023","name":"975ml Bottle - 5 PU, 27000 Bph CS","setpoint_pu":5.3,"lowest_pu_allowed":5.0,"low_alarm_pu":4.9,"high_alarm_pu":12.5,"capacity_bph":27000,"max_speed_ms":0.006271,"min_speed_ms":0.001881,"diameter_m":0.0874,"liquid_weight_kg":0.975,"container_weight_kg":0.669,"heat_capacity_jk":4781.4585,"avg_heat_up_coeff":0.001989,"avg_heat_down_coeff":0.001798,"avg_heat_gap_coeff":0.000945,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[28.5,35.5,47.5,58.5,60.5,59.5,50.0,39.0,30.5,26.0,24.0]},
  {"key":"024 - 975ml Bottle - 8 PU - BUD, 24000 Bph CS","id":24,"product_no":"024","name":"975ml Bottle - 8 PU - BUD, 24000 Bph CS","setpoint_pu":8.5,"lowest_pu_allowed":8.0,"low_alarm_pu":7.8,"high_alarm_pu":20.0,"capacity_bph":24000,"max_speed_ms":0.005574,"min_speed_ms":0.001672,"diameter_m":0.0874,"liquid_weight_kg":0.975,"container_weight_kg":0.669,"heat_capacity_jk":4781.4585,"avg_heat_up_coeff":0.001989,"avg_heat_down_coeff":0.001798,"avg_heat_gap_coeff":0.000945,"infeed_temp_c":5.0,"discharge_temp_c":29.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,37.0,49.0,59.5,61.0,60.5,51.5,39.5,30.5,25.0,23.0]},
  {"key":"025 - 975ml Bottle - 15 PU - Stella, 23000 Bph CS","id":25,"product_no":"025","name":"975ml Bottle - 15 PU - Stella, 23000 Bph CS","setpoint_pu":15.9,"lowest_pu_allowed":15.0,"low_alarm_pu":14.7,"high_alarm_pu":37.5,"capacity_bph":23000,"max_speed_ms":0.005342,"min_speed_ms":0.001603,"diameter_m":0.0874,"liquid_weight_kg":0.975,"container_weight_kg":0.669,"heat_capacity_jk":4781.4585,"avg_heat_up_coeff":0.001989,"avg_heat_down_coeff":0.001798,"avg_heat_gap_coeff":0.000945,"infeed_temp_c":5.0,"discharge_temp_c":31.6,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.5,41.0,54.0,62.5,64.0,63.5,55.0,42.0,31.5,26.5,24.0]},
  {"key":"026 - Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS","id":27,"product_no":"026","name":"Lata 410 - Fila Quilmes - 10 PU, 85000 Bph CS","setpoint_pu":10.6,"lowest_pu_allowed":10.0,"low_alarm_pu":9.8,"high_alarm_pu":25.0,"capacity_bph":85000,"max_speed_ms":0.009525,"min_speed_ms":0.002858,"diameter_m":0.06071,"liquid_weight_kg":0.411,"container_weight_kg":0.014,"heat_capacity_jk":1733.088,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":4.0,"discharge_temp_c":21.93,"min_temp_pu_pickup_c":50.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,33.0,46.0,55.5,60.5,61.0,60.5,43.0,34.0,29.0,22.0]},
  {"key":"027 - Lata 410 - Brahma Chopp - 10 PU, 85000 Bph CS","id":28,"product_no":"027","name":"Lata 410 - Brahma Chopp - 10 PU, 85000 Bph CS","setpoint_pu":10.6,"lowest_pu_allowed":10.0,"low_alarm_pu":9.8,"high_alarm_pu":25.0,"capacity_bph":85000,"max_speed_ms":0.009525,"min_speed_ms":0.002858,"diameter_m":0.06071,"liquid_weight_kg":0.411,"container_weight_kg":0.014,"heat_capacity_jk":1733.088,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":4.0,"discharge_temp_c":21.93,"min_temp_pu_pickup_c":50.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.0,33.0,46.0,55.5,60.5,61.0,60.5,43.0,34.0,29.0,22.0]},
  {"key":"028 - Lata 410 - Stella Artois - 15 PU, 85000 Bph CS","id":29,"product_no":"028","name":"Lata 410 - Stella Artois - 15 PU, 85000 Bph CS","setpoint_pu":15.9,"lowest_pu_allowed":15.0,"low_alarm_pu":14.7,"high_alarm_pu":37.5,"capacity_bph":85000,"max_speed_ms":0.009525,"min_speed_ms":0.002858,"diameter_m":0.06071,"liquid_weight_kg":0.411,"container_weight_kg":0.014,"heat_capacity_jk":1733.088,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":4.0,"discharge_temp_c":22.17,"min_temp_pu_pickup_c":55.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[29.5,37.0,50.0,59.5,62.5,63.0,62.0,45.0,35.0,29.5,22.5]},
  {"key":"029 - Lata 410 - Budweiser - 8 PU, 85000 Bph CS","id":30,"product_no":"029","name":"Lata 410 - Budweiser - 8 PU, 85000 Bph CS","setpoint_pu":8.5,"lowest_pu_allowed":8.0,"low_alarm_pu":7.8,"high_alarm_pu":20.0,"capacity_bph":85000,"max_speed_ms":0.009525,"min_speed_ms":0.002858,"diameter_m":0.06071,"liquid_weight_kg":0.411,"container_weight_kg":0.014,"heat_capacity_jk":1733.088,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":4.0,"discharge_temp_c":21.71,"min_temp_pu_pickup_c":50.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[28.5,32.5,44.5,54.5,59.0,59.5,59.0,42.0,33.0,28.5,22.0]},
  {"key":"030 - Lata 410 - Quilmes Stout - 25 PU, 85000 Bph CS","id":31,"product_no":"030","name":"Lata 410 - Quilmes Stout - 25 PU, 85000 Bph CS","setpoint_pu":26.5,"lowest_pu_allowed":25.0,"low_alarm_pu":24.5,"high_alarm_pu":62.5,"capacity_bph":85000,"max_speed_ms":0.009525,"min_speed_ms":0.002858,"diameter_m":0.06071,"liquid_weight_kg":0.411,"container_weight_kg":0.014,"heat_capacity_jk":1733.088,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":4.0,"discharge_temp_c":22.65,"min_temp_pu_pickup_c":50.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[30.0,41.0,54.5,62.0,64.0,64.5,63.5,46.0,35.5,30.0,23.0]},
  {"key":"031 - 473ml Can - 30 PU, 72000 Bph CS","id":32,"product_no":"031","name":"473ml Can - 30 PU, 72000 Bph CS","setpoint_pu":31.8,"lowest_pu_allowed":30.0,"low_alarm_pu":29.4,"high_alarm_pu":75.0,"capacity_bph":72000,"max_speed_ms":0.009536,"min_speed_ms":0.002861,"diameter_m":0.066,"liquid_weight_kg":0.473,"container_weight_kg":0.014,"heat_capacity_jk":1992.62,"avg_heat_up_coeff":0.008016,"avg_heat_down_coeff":0.006618,"avg_heat_gap_coeff":0.003004,"infeed_temp_c":5.0,"discharge_temp_c":23.63,"min_temp_pu_pickup_c":55.0,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[30.0,42.5,55.5,63.0,64.5,65.0,64.0,46.5,36.0,30.0,23.5]},
  {"key":"999 - Boil-out","id":26,"product_no":"999","name":"Boil-out","setpoint_pu":1.0,"lowest_pu_allowed":0.0,"low_alarm_pu":0.0,"high_alarm_pu":100.0,"capacity_bph":0,"max_speed_ms":0.0,"min_speed_ms":0.0,"diameter_m":0.06,"liquid_weight_kg":0.5,"container_weight_kg":0.25,"heat_capacity_jk":2000.0,"avg_heat_up_coeff":0.0,"avg_heat_down_coeff":0.0,"avg_heat_gap_coeff":0.0,"infeed_temp_c":4.0,"discharge_temp_c":0.0,"min_temp_pu_pickup_c":50.8,"past_par_x":60.0,"past_par_z":6.946803,"zone_setpoints_c":[25.0,25.0,25.0,25.0,25.0,25.0,25.0,25.0,25.0,25.0,25.0]}
]""")

RECIPES_KRONES_DB = {item.pop("key"): item for item in _RAW_DB}


def adapt_zone_setpoints(raw_sp: list[float] | None, n_zones: int) -> list[float]:
    if not raw_sp:
        base = np.linspace(29.0, 62.5, max(1, n_zones // 2 + 1))
        cool = np.linspace(55.0, 24.0, max(1, n_zones - len(base)))
        arr = np.concatenate([base, cool])[:n_zones]
        return [float(np.round(v, 1)) for v in np.pad(arr, (0, max(0, n_zones - len(arr))), constant_values=25.0)]
    arr = np.array(raw_sp, dtype=float)
    if len(arr) == n_zones:
        return [float(np.round(v, 1)) for v in arr]
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, n_zones)
    return [float(np.round(v, 1)) for v in np.interp(x_new, x_old, arr)]


def bph_to_speed_ms(bph: float, diameter_m: float, belt_width_m: float, decks: int, packing_eff: float = 0.82) -> float:
    d_safe = max(diameter_m, 0.01)
    footprint = max((d_safe ** 2) / max(packing_eff, 0.2), 1e-4)
    total_per_meter = max(belt_width_m / footprint, 1.0) * max(decks, 1)
    return (bph / 3600.0) / total_per_meter


def speed_ms_to_bph(speed_ms: float, diameter_m: float, belt_width_m: float, decks: int, packing_eff: float = 0.82) -> float:
    d_safe = max(diameter_m, 0.01)
    footprint = max((d_safe ** 2) / max(packing_eff, 0.2), 1e-4)
    total_per_meter = max(belt_width_m / footprint, 1.0) * max(decks, 1)
    return speed_ms * 3600.0 * total_per_meter


def synthesize_container_recipe(
    name: str, volume_ml: int, diameter_mm: float, container_weight_g: float,
    material: str, target_pu: float, target_bph: float, belt_width_m: float, decks: int,
    n_zones: int, infeed_temp_c: float = 4.5, max_discharge_temp_c: float = 30.0, min_pickup_temp_c: float = 50.8,
) -> dict:
    props = MATERIAL_PROPS[material]
    m_liq_kg = volume_ml * 1e-3 * 1.005
    m_env_kg = container_weight_g * 1e-3
    d_m = max(diameter_mm * 1e-3, 0.01)
    h_m = (4.0 * (volume_ml * 1e-6) / (np.pi * (d_m ** 2))) * 1.08
    area_eff_m2 = np.pi * d_m * h_m + 0.5 * np.pi * (d_m ** 2)
    heat_capacity_jk = m_liq_kg * CP_BEER + m_env_kg * props["cp"]
    speed_ms = bph_to_speed_ms(target_bph, d_m, belt_width_m, decks)
    return {
        "id": 99, "product_no": "GEN", "name": name, "volume_ml": int(volume_ml),
        "material": material, "decks": int(decks), "setpoint_pu": float(target_pu),
        "lowest_pu_allowed": round(target_pu * 0.94, 2), "low_alarm_pu": round(target_pu * 0.92, 2),
        "high_alarm_pu": round(target_pu * 2.5, 2), "capacity_bph": int(round(target_bph)),
        "max_speed_ms": round(speed_ms, 6), "min_speed_ms": round(speed_ms * 0.30, 6),
        "diameter_m": round(d_m, 5), "liquid_weight_kg": round(m_liq_kg, 4),
        "container_weight_kg": round(m_env_kg, 4), "heat_capacity_jk": round(heat_capacity_jk, 4),
        "avg_heat_up_coeff": round((props["u_up"] * area_eff_m2) / heat_capacity_jk, 6),
        "avg_heat_down_coeff": round((props["u_down"] * area_eff_m2) / heat_capacity_jk, 6),
        "avg_heat_gap_coeff": round((props["u_gap"] * area_eff_m2) / heat_capacity_jk, 6),
        "infeed_temp_c": float(infeed_temp_c), "discharge_temp_c": float(max_discharge_temp_c),
        "min_temp_pu_pickup_c": float(min_pickup_temp_c), "past_par_x": 60.0, "past_par_z": 6.946803,
        "zone_setpoints_c": adapt_zone_setpoints(None, n_zones),
    }


def simulate_tunnel(zone_temps: np.ndarray, zone_lengths_m: np.ndarray, speed_ms: float, rec: dict, dx_m: float = 0.05):
    t_prod = float(rec["infeed_temp_c"])
    pu_acc, pos_m = 0.0, 0.0
    x_list, t_list, z_temp_list, pu_list, z_list = [], [], [], [], []
    for idx, (z_temp, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        steps = max(1, int(round(z_len / dx_m)))
        step_len = z_len / steps
        step_dt = step_len / max(speed_ms, 1e-5)
        for _ in range(steps):
            k = rec["avg_heat_up_coeff"] if z_temp >= t_prod else rec["avg_heat_down_coeff"]
            t_prod = t_prod + (z_temp - t_prod) * (1.0 - np.exp(-k * step_dt))
            if t_prod >= rec["min_temp_pu_pickup_c"]:
                pu_acc += (step_dt / 60.0) * (10.0 ** ((t_prod - rec["past_par_x"]) / rec["past_par_z"]))
            pos_m += step_len
            x_list.append(pos_m)
            t_list.append(t_prod)
            z_temp_list.append(float(z_temp))
            pu_list.append(pu_acc)
            z_list.append(f"Cámara {idx}")
    df_prof = pd.DataFrame({
        "Distancia (m)": np.round(x_list, 2),
        "Cámara": z_list,
        "Temp. Cámara (Setpoint)": np.round(z_temp_list, 2),
        "Temperatura de la botella": np.round(t_list, 2),
        "UPs Acumuladas": np.round(pu_list, 2),
    })
    return df_prof, float(pu_acc), float(t_prod), float(np.max(t_list))


def optimize_zone_setpoints(rec: dict, zone_lengths_m: np.ndarray, speed_ms: float, base_temps: np.ndarray, past_indices: list[int], cool_indices: list[int], max_peak_c: float = 63.5) -> np.ndarray:
    opt_idx = past_indices + cool_indices
    bounds = [(49.0, 74.0) for _ in past_indices] + [(18.0, 45.0) for _ in cool_indices]

    def loss_fn(x):
        cand = base_temps.copy()
        cand[opt_idx] = x
        _, pu_f, t_out, t_peak = simulate_tunnel(cand, zone_lengths_m, speed_ms, rec)
        return (
            12.0 * (pu_f - rec["setpoint_pu"]) ** 2
            + 5.0 * max(0.0, t_out - rec["discharge_temp_c"]) ** 2
            + 25.0 * max(0.0, t_peak - max_peak_c) ** 2
            + 0.05 * float(np.sum(np.diff(cand) ** 2))
        )

    res = minimize(loss_fn, base_temps[opt_idx].copy(), method="L-BFGS-B", bounds=bounds)
    out_temps = base_temps.copy()
    out_temps[opt_idx] = np.round(res.x, 1)
    return out_temps


def build_combined_chart(df_prof: pd.DataFrame, target_pu: float, max_peak_c: float, title_text: str):
    base = alt.Chart(df_prof).encode(x=alt.X("Distancia (m):Q", title="Distancia del Túnel (m)"))

    camaras_bars = (
        base.mark_bar(color="#1d6ff2", opacity=0.45)
        .encode(
            y=alt.Y("Temp. Cámara (Setpoint):Q", title="Temperatura (°C)", scale=alt.Scale(zero=False)),
            tooltip=["Distancia (m)", "Cámara", "Temp. Cámara (Setpoint)", "Temperatura de la botella", "UPs Acumuladas"],
        )
    )

    botella_line = (
        base.mark_line(color="#ff2b2b", strokeWidth=3)
        .encode(
            y=alt.Y("Temperatura de la botella:Q", scale=alt.Scale(zero=False)),
            tooltip=["Distancia (m)", "Cámara", "Temp. Cámara (Setpoint)", "Temperatura de la botella", "UPs Acumuladas"],
        )
    )

    pu_area = (
        base.mark_area(
            color="#e6d619",
            fillOpacity=0.28,
            line={"color": "#f5e027", "strokeWidth": 2.5},
        )
        .encode(
            y=alt.Y("UPs Acumuladas:Q", title="UPs Acumuladas", scale=alt.Scale(zero=True)),
            tooltip=["Distancia (m)", "Cámara", "Temp. Cámara (Setpoint)", "Temperatura de la botella", "UPs Acumuladas"],
        )
    )

    ref_df = pd.DataFrame({"y_temp": [max_peak_c], "y_pu": [target_pu]})
    max_temp_rule = alt.Chart(ref_df).mark_rule(color="#ffa500", strokeDash=[5, 4], strokeWidth=1.5).encode(y="y_temp:Q")
    target_pu_rule = (
        alt.Chart(ref_df)
        .mark_rule(color="#2ecc71", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(y=alt.Y("y_pu:Q", axis=alt.Axis(orient="right")))
    )

    temp_layer = alt.layer(camaras_bars, botella_line, max_temp_rule).resolve_scale(y="shared")
    pu_layer = alt.layer(pu_area, target_pu_rule).resolve_scale(y="shared")

    return (
        alt.layer(temp_layer, pu_layer)
        .resolve_scale(y="independent")
        .properties(title=title_text, height=440)
        .interactive()
    )


st.title("Simulador Predictivo - Pasteurizador de Cerveza")
st.caption("Gemelo digital con setpoints automáticos por receta de tabProduct, autoajuste por volumen, cadencia en BPH (1 o 2 pisos), KPIs y UPs acumuladas.")

if "custom_recipes" not in st.session_state:
    st.session_state.custom_recipes = {}

with st.sidebar:
    st.header("Configuración de Túnel y Envase")
    modo = st.radio("Modo de receta", ["Receta de Base de Datos (tabProduct)", "Generador Automático por Volumen"])
    arquitectura = st.selectbox("Arquitectura del Túnel", ["1 Piso (Single-Deck)", "2 Pisos (Double-Deck)"])
    decks = 1 if "1 Piso" in arquitectura else 2
    n_zones = st.selectbox("Número de Cámaras / Zonas", [9, 10, 11, 12], index=2)
    total_len = st.number_input("Longitud Total del Túnel (m)", min_value=10.0, max_value=45.0, value=22.0, step=0.5)
    belt_width = st.slider("Ancho Útil del Pasteurizador (m)", min_value=1.5, max_value=6.0, value=4.5, step=0.1)

    if modo == "Receta de Base de Datos (tabProduct)":
        catalogo = {**RECIPES_KRONES_DB, **st.session_state.custom_recipes}
        receta_key = st.selectbox("Seleccionar receta (tabProduct)", list(catalogo.keys()))
        receta_activa = catalogo[receta_key].copy()
        base_bph_db = receta_activa["capacity_bph"] * decks if receta_activa["capacity_bph"] > 0 else 20000 * decks
        bph_input = st.number_input(f"Cadencia ({arquitectura}) [BPH]", min_value=1000, max_value=240000, value=int(base_bph_db), step=1000, key=f"bph_db_{receta_key}_{decks}")
        preset_temps = adapt_zone_setpoints(receta_activa.get("zone_setpoints_c"), n_zones)
    else:
        vol_sel = st.selectbox("Volumen neto (ml)", [330, 340, 500, 710, 740, 970, 1000, 1200], index=0)
        material_sel = st.selectbox("Material del envase", list(MATERIAL_PROPS.keys()))
        mat_key = MATERIAL_PROPS[material_sel]["key"]
        auto_diam_mm, auto_weight_g = VOLUME_DEFAULTS[vol_sel][mat_key]
        diam_mm = st.number_input("Diámetro envase (mm) [auto]", min_value=40.0, max_value=130.0, value=float(auto_diam_mm), step=0.5, key=f"diam_{vol_sel}_{mat_key}")
        cont_g = st.number_input("Peso envase vacío (g) [auto]", min_value=5.0, max_value=1200.0, value=float(auto_weight_g), step=1.0, key=f"weight_{vol_sel}_{mat_key}")
        pu_obj = st.number_input("UPs Objetivo", min_value=1.0, max_value=80.0, value=12.0, step=0.5)
        t_desc_max = st.number_input("Temp. Descarga Máx. (°C)", min_value=15.0, max_value=45.0, value=29.5, step=0.5)
        default_bph = (65000 if "Aluminio" in material_sel else 32000) * decks
        bph_input = st.number_input(f"Cadencia ({arquitectura}) [BPH]", min_value=2000, max_value=240000, value=int(default_bph), step=1000, key=f"bph_{decks}_{mat_key}")
        nombre_rec = f"{vol_sel}ml {mat_key.upper()} ({decks}P) - {pu_obj} PU"
        receta_activa = synthesize_container_recipe(
            nombre_rec, vol_sel, diam_mm, cont_g, material_sel, pu_obj, bph_input, belt_width, decks, n_zones, max_discharge_temp_c=t_desc_max
        )
        preset_temps = receta_activa["zone_setpoints_c"]
        if st.button("Guardar receta generada"):
            st.session_state.custom_recipes[nombre_rec] = receta_activa
            st.success("Receta guardada en la sesión.")

    speed_ms = bph_to_speed_ms(bph_input, receta_activa["diameter_m"], belt_width, decks)
    bph_real = speed_ms_to_bph(speed_ms, receta_activa["diameter_m"], belt_width, decks)

# Sincroniza los setpoints de cámaras cuando cambia la receta o el número de cámaras
sync_signature = f"{modo}|{receta_activa.get('name', '')}|{n_zones}|{preset_temps}"
if st.session_state.get("last_sp_sync") != sync_signature:
    for idx_s, val_s in enumerate(preset_temps):
        st.session_state[f"z_sp_{idx_s}"] = float(val_s)
    st.session_state["last_sp_sync"] = sync_signature

zone_lengths = np.full(n_zones, total_len / n_zones)

st.subheader("Variables Operativas: Setpoints de Temperatura por Cámara")
zone_temps = []
for start_i in range(0, n_zones, 6):
    row_cols = st.columns(6)
    for j in range(6):
        idx = start_i + j
        if idx < n_zones:
            with row_cols[j]:
                default_v = float(preset_temps[idx])
                zone_temps.append(
                    st.number_input(
                        f"Cámara {idx + 1} (°C)",
                        min_value=10.0,
                        max_value=95.0,
                        value=st.session_state.get(f"z_sp_{idx}", default_v),
                        step=0.5,
                        key=f"z_sp_{idx}",
                    )
                )

zone_temps_arr = np.array(zone_temps, dtype=float)
past_idx = [i for i in range(1, max(2, n_zones - 2))]
cool_idx = [i for i in range(max(2, n_zones - 2), n_zones)]

if st.button("Auto-optimizar Setpoints para UPs Objetivo"):
    opt_arr = optimize_zone_setpoints(receta_activa, zone_lengths, speed_ms, zone_temps_arr, past_idx, cool_idx)
    for i, v in enumerate(opt_arr):
        st.session_state[f"z_sp_{i}"] = float(v)
    st.rerun()

df_prof, pu_final, t_discharge, t_peak = simulate_tunnel(zone_temps_arr, zone_lengths, speed_ms, receta_activa)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("UPs Acumuladas Predichas", f"{pu_final:.2f}", delta=f"Obj: {receta_activa['setpoint_pu']:.1f}")
k2.metric("Cadencia Operativa", f"{bph_real:,.0f} BPH", delta=arquitectura)
k3.metric("Velocidad Cinta", f"{speed_ms:.4f} m/s")
k4.metric("Temp. Descarga", f"{t_discharge:.2f} °C", delta=f"Lím: {receta_activa['discharge_temp_c']:.1f} °C")
k5.metric("Temp. Pico Botella", f"{t_peak:.2f} °C")

st.markdown("**Leyenda:** Barras azules = Temp. Cámara (Setpoint) | Línea roja = Temperatura de la botella | Área amarilla translúcida = UPs Acumuladas")
chart_main = build_combined_chart(
    df_prof=df_prof,
    target_pu=receta_activa["setpoint_pu"],
    max_peak_c=63.5,
    title_text=f"Perfil Térmico y UPs Acumuladas — {receta_activa['name']}",
)
st.altair_chart(chart_main, use_container_width=True)

with st.expander("Detalle de parámetros y tabla de perfil"):
    st.json(receta_activa)
    st.dataframe(df_prof, use_container_width=True)
    st.download_button(
        "Descargar receta (JSON)",
        data=json.dumps(receta_activa, indent=2),
        file_name=f"{receta_activa['name'].replace(' ', '_')}.json",
        mime="application/json",
    )
