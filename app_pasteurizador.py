import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class PasteurizerDeepSimulator(nn.Module):
    def __init__(self, static_input_dim, dynamic_input_dim, hidden_dim, seq_len):
        super(PasteurizerDeepSimulator, self).__init__()
        self.seq_len = seq_len
        self.static_fc = nn.Sequential(nn.Linear(static_input_dim, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.lstm = nn.LSTM(input_size=dynamic_input_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True)
        self.regressor = nn.Sequential(nn.Linear(16 + hidden_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, static_features, dynamic_sequences):
        batch_size, seq_len, _ = dynamic_sequences.shape
        static_out = self.static_fc(static_features)
        static_expanded = static_out.unsqueeze(1).repeat(1, seq_len, 1)
        lstm_out, _ = self.lstm(dynamic_sequences)
        combined = torch.cat((static_expanded, lstm_out), dim=2)
        return self.regressor(combined).squeeze(-1)

def calculate_pu(temp_curve, dt_minutes, kill_point=55.0):
    """
    Calcula la letalidad y UP acumuladas a partir del Killing Point (>= 55 °C).
    """
    lethality_rate = np.where(temp_curve >= kill_point, 10 ** ((temp_curve - 60.0) / 10.0), 0.0)
    return lethality_rate, np.cumsum(lethality_rate * dt_minutes)

@st.cache_resource
def load_model(seq_len):
    model = PasteurizerDeepSimulator(6, 3, 32, seq_len)
    try:
        model.load_state_dict(torch.load('modelo_pasteurizador.pth', map_location=torch.device('cpu')))
    except:
        pass
    model.eval()
    return model

st.set_page_config(page_title="Simulador Krones - Pasteurizador", layout="wide")

# --- BARRA LATERAL CON PARÁMETROS KRONES ---
try:
    st.sidebar.image("pexels-criss-30848808.jpg", caption="Monitoreo Krones - Línea de Aluminio", use_container_width=True)
except:
    st.sidebar.warning("Sube 'pexels-criss-30848808.jpg' al panel de archivos de Colab.")

st.title("Simulador Predictivo Krones - Pasteurizador de Cerveza")
st.markdown("Modelo híbrido configurado con parámetros OEM y gráficos personalizados de alta precisión.")

st.sidebar.markdown("---")
st.sidebar.header("1. Características Físicas del Equipo")
longitud_tunel = st.sidebar.number_input("Longitud Total del Túnel (m)", 5.0, 50.0, 22.0, 0.5)
ancho_tunel_m = st.sidebar.slider("Ancho Útil del Pasteurizador (m)", 3.0, 7.0, 4.5, 0.1)
num_zonas = st.sidebar.selectbox("Número de Cámaras / Zonas", [5, 7, 9, 11, 12, 13], index=3)
tipo_pisos = st.sidebar.selectbox("Arquitectura del Túnel", ["1 Piso (Single-Deck)", "2 Pisos (Double-Deck)"], index=0)
multiplicador_pisos = 2 if "2 Pisos" in tipo_pisos else 1

velocidad_cm_min = st.sidebar.slider("Velocidad de Cinta (cm/min)", 20.0, 200.0, 55.0, 0.1, format="%.1f")
velocidad_cinta_m = velocidad_cm_min / 100.0
tiempo_residencia_total = longitud_tunel / velocidad_cinta_m

st.sidebar.markdown("---")
st.sidebar.header("2. Coeficientes Krones y HeatCapacity (OEM)")
avg_heat_up_coeff = st.sidebar.number_input("AverageHeatUpCoeff", min_value=0.001, max_value=0.050, value=0.0065, step=0.0005, format="%.4f")
avg_heat_gap_coeff = st.sidebar.number_input("AverageHeatGapCoeff", min_value=0.001, max_value=0.050, value=0.0066, step=0.0005, format="%.4f")
avg_heat_down_coeff = st.sidebar.number_input("AverageHeatDownCoeff", min_value=0.001, max_value=0.050, value=0.0030, step=0.0005, format="%.4f")
heat_capacity = st.sidebar.number_input("HeatCapacity", min_value=500.0, max_value=10000.0, value=1992.62, step=10.0)

st.sidebar.markdown("---")
st.sidebar.header("3. Características del Envase y Producto")
tipo_envase = st.sidebar.selectbox("Envase", ["Lata de Aluminio", "Botella de Vidrio Retornable", "Botella de Vidrio No Retornable", "Botella PET"])
volumen_ml = st.sidebar.selectbox("Volumen (cc)", [330, 355, 473, 500, 710, 740, 1000], index=2)

temp_inicial = st.sidebar.slider("Temp Inicial (°C)", 1.0, 15.0, 4.0, 0.5)
pu_objetivo = st.sidebar.number_input("UP Objetivo", 5.0, 40.0, 18.0, 0.5)
killing_point = st.sidebar.slider("Killing Point - Inicio UP (°C)", 50.0, 60.0, 55.0, 0.5)

envase_map = {"Lata de Aluminio": (1.0, 1.8), "Botella de Vidrio No Retornable": (2.0, 3.2), "Botella de Vidrio Retornable": (3.0, 4.1), "Botella PET": (4.0, 3.8)}
envase_code, base_inertia = envase_map[tipo_envase]

thermal_inertia = base_inertia * (heat_capacity / 1992.62) * ((volumen_ml / 355.0) ** 0.35)

# Cálculo de BPH
specs_envase = {
    330:  {"pitch": 6.5, "diam": 6.0},
    355:  {"pitch": 6.8, "diam": 6.6},
    473:  {"pitch": 7.5, "diam": 6.6},
    500:  {"pitch": 7.8, "diam": 6.8},
    710:  {"pitch": 9.5, "diam": 7.5},
    740:  {"pitch": 9.8, "diam": 7.8},
    1000: {"pitch": 10.5, "diam": 8.5}
}
env_info = specs_envase.get(volumen_ml, {"pitch": 7.5, "diam": 6.6})
pitch_cm = env_info["pitch"]
diametro_envase_cm = env_info["diam"]

carriles_transversales = int((ancho_tunel_m * 100.0) / diametro_envase_cm)
botellas_por_minuto = (velocidad_cm_min / pitch_cm) * carriles_transversales * multiplicador_pisos
botellas_por_hora = botellas_por_minuto * 60

st.subheader("4. Variables Operativas: Setpoints de Temperatura por Cámara")

defaults_map = {
    5:  [35.0, 62.0, 62.0, 40.0, 24.0],
    7:  [32.0, 48.0, 62.5, 62.5, 46.0, 30.0, 22.0],
    9:  [30.0, 44.0, 56.0, 62.5, 62.5, 52.0, 40.0, 28.0, 21.0],
    11: [29.0, 33.0, 40.0, 48.0, 56.0, 62.5, 62.5, 54.0, 45.0, 35.0, 24.0],
    12: [28.0, 35.0, 44.0, 53.0, 61.0, 62.5, 62.5, 57.0, 48.0, 38.0, 28.0, 21.0],
    13: [28.0, 34.0, 41.0, 49.0, 57.0, 62.0, 62.5, 59.0, 51.0, 42.0, 32.0, 24.0, 20.0]
}
defaults = defaults_map.get(num_zonas, [40.0] * num_zonas)

cols = st.columns(min(num_zonas, 6))
setpoints_agua = []

for idx in range(num_zonas):
    col_target = cols[idx % len(cols)]
    with col_target:
        st.markdown(f"**Cámara {idx + 1}**")
        t_sp = st.number_input(f"Temp Agua (°C)", 15.0, 75.0, defaults[idx], 0.5, key=f"t_{idx}")
        setpoints_agua.append(t_sp)

steps_per_zone = 8
seq_len = num_zonas * steps_per_zone
dt_minutes = tiempo_residencia_total / seq_len
time_axis = np.linspace(0, tiempo_residencia_total, seq_len)

water_temps = []
for z_idx, t_sp in enumerate(setpoints_agua):
    for _ in range(steps_per_zone):
        water_temps.append(t_sp)
water_temps = np.array(water_temps)

coefficients_sequence = []
for i in range(seq_len):
    w_temp = water_temps[i]
    if i == 0:
        grad = 0
    else:
        grad = water_temps[i] - water_temps[i-1]

    if w_temp >= 60.0 and abs(grad) < 0.2:
        coeff = avg_heat_gap_coeff
    elif grad > 0 or (i < seq_len // 2 and w_temp > temp_inicial):
        coeff = avg_heat_up_coeff
    else:
        coeff = avg_heat_down_coeff
    coefficients_sequence.append(coeff)

coefficients_sequence = np.array(coefficients_sequence)

dynamic_seq = []
for z_idx in range(num_zonas):
    for _ in range(steps_per_zone):
        dynamic_seq.append([setpoints_agua[z_idx], avg_heat_up_coeff, dt_minutes])

static_features = torch.tensor([[longitud_tunel / 50.0, num_zonas / 15.0, velocidad_cinta_m / 2.5, envase_code / 4.0, volumen_ml / 1000.0, temp_inicial / 20.0]], dtype=torch.float32)
dynamic_tensor = torch.tensor([dynamic_seq], dtype=torch.float32)

model = load_model(seq_len)
with torch.no_grad():
    nn_residual = model(static_features, dynamic_tensor).numpy()[0]

t_core = np.zeros_like(water_temps)
t_core[0] = temp_inicial
for i in range(1, len(water_temps)):
    k_coeff = coefficients_sequence[i]
    alpha = np.clip((k_coeff * 100.0 / thermal_inertia) * dt_minutes, 0.02, 0.90)
    t_core[i] = t_core[i-1] + alpha * (water_temps[i] - t_core[i-1]) + (nn_residual[i] * 0.02)

_, pu_cumulative = calculate_pu(t_core, dt_minutes, kill_point=killing_point)
pu_final = pu_cumulative[-1]

st.markdown("---")
st.subheader("Resultados y KPIs de Planta")
k1, k2, k3, k4 = st.columns(4)

k1.metric(
    label="UP Totales Predichas",
    value=f"{pu_final:.2f} UP",
    delta=f"{pu_final - pu_objetivo:+.2f} vs Obj",
    delta_color="normal" if abs(pu_final - pu_objetivo) <= 2.5 else "inverse"
)
k2.metric(label="Capacidad de Línea", value=f"{int(botellas_por_hora):,} BPH", delta=f"{carriles_transversales} carriles / {tipo_pisos}")
k3.metric(label="Temp Máxima Núcleo", value=f"{np.max(t_core):.1f} °C")
k4.metric(label="Residencia / Temp. Salida", value=f"{tiempo_residencia_total:.1f} min / {t_core[-1]:.1f} °C")

# --- GRÁFICO PERSONALIZADO ---
fig = make_subplots(specs=[[{"secondary_y": True}]])

# 1. Temp Agua (Setpoints) -> Azul línea continua
fig.add_trace(go.Scatter(
    x=time_axis, y=water_temps,
    name="Temp Agua (Setpoints)",
    line=dict(color="blue", dash="solid")
), secondary_y=False)

# 2. Temp Núcleo (Lata/Vidrio) -> Rojo continuo
fig.add_trace(go.Scatter(
    x=time_axis, y=t_core,
    name=f"Temp Núcleo ({tipo_envase})",
    line=dict(color="red", width=3, dash="solid")
), secondary_y=False)

# 3. UP Acumuladas -> Amarillo con relleno semitransparente
fig.add_trace(go.Scatter(
    x=time_axis, y=pu_cumulative,
    name="UP Acumuladas",
    line=dict(color="gold"),
    fill="tozeroy",
    fillcolor="rgba(255, 255, 0, 0.25)"
), secondary_y=True)

# 4. Línea horizontal punteada de temperatura máxima en verde
max_temp_val = np.max(t_core)
fig.add_hline(
    y=max_temp_val,
    line_dash="dash",
    line_color="green",
    annotation_text=f"Máx Temp: {max_temp_val:.1f}°C",
    secondary_y=False
)

# Línea de referencia UP objetivo
fig.add_hline(
    y=pu_objetivo,
    line_dash="dot",
    line_color="darkorange",
    annotation_text=f"Obj: {pu_objetivo} UP",
    secondary_y=True
)

fig.update_layout(
    height=480,
    hovermode="x unified",
    title=f"Perfil Térmico Krones y Letalidad Acumulada ({tipo_envase})"
)
st.plotly_chart(fig, use_container_width=True)
