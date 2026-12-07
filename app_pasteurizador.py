import numpy as np
from scipy.optimize import minimize

# Constantes caloríficas calibradas con tabProduct (Krones WinPastDim)
CP_CERVEZA = 4180.0  # J/(kg·K)
MATERIAL_PROPS = {
    "Aluminio (Lata)": {"cp": 900.0, "u_up": 515.0, "u_down": 485.0, "u_gap": 200.0, "max_dt_shock": 35.0},
    "Vidrio (Botella)": {"cp": 840.0, "u_up": 240.0, "u_down": 225.0, "u_gap": 115.0, "max_dt_shock": 22.0},
    "PET": {"cp": 1200.0, "u_up": 210.0, "u_down": 195.0, "u_gap": 100.0, "max_dt_shock": 30.0},
}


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
    """Genera los parámetros termofísicos y cinemáticos de un envase nuevo para el gemelo digital."""
    props = MATERIAL_PROPS[material]
    v_liq_m3 = volume_ml * 1e-6
    m_liq_kg = volume_ml * 1e-3 * 1.005  # densidad cerveza ~1.005 kg/L
    m_env_kg = container_weight_g * 1e-3
    d_m = diameter_mm * 1e-3

    # Altura estimada y área de transferencia húmeda efectiva
    h_m = (4.0 * v_liq_m3 / (np.pi * d_m**2)) * 1.08
    area_eff_m2 = np.pi * d_m * h_m + 0.5 * np.pi * (d_m**2)

    # Capacidad calorífica total [J/K] y coeficientes k = (U * A) / Cp [1/s]
    heat_capacity_jk = m_liq_kg * CP_BEER + m_env_kg * props["cp"]
    k_up = (props["u_up"] * area_eff_m2) / heat_capacity_jk
    k_down = (props["u_down"] * area_eff_m2) / heat_capacity_jk
    k_gap = (props["u_gap"] * area_eff_m2) / heat_capacity_jk

    # Velocidad lineal de cinta [m/s] necesaria para la cadencia (Bph)
    area_footprint_m2 = (d_m**2) / packing_efficiency
    containers_per_m = belt_width_m / area_footprint_m2
    speed_ms = (capacity_bph / 3600.0) / containers_per_m

    return {
        "name": name,
        "material": material,
        "setpoint_pu": float(target_pu),
        "lowest_pu_allowed": round(target_pu * 0.94, 2),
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
        "max_dt_shock": props["max_dt_shock"],
    }


def simulate_tunnel(zone_temps: np.ndarray, zone_lengths_m: np.ndarray, speed_ms: float, rec: dict, dx_m: float = 0.05):
    """Simula el perfil espacial de temperatura y UP a lo largo del túnel."""
    dt_sec = dx_m / max(speed_ms, 1e-5)
    t_prod = rec["infeed_temp_c"]
    pu_acc = 0.0
    t_profile = []
    pu_profile = []

    for z_temp, z_len in zip(zone_temps, zone_lengths_m):
        steps = max(1, int(round(z_len / dx_m)))
        for _ in range(steps):
            k = rec["avg_heat_up_coeff"] if z_temp >= t_prod else rec["avg_heat_down_coeff"]
            t_prod = t_prod + (z_temp - t_prod) * (1.0 - np.exp(-k * dt_sec))
            if t_prod >= rec["min_temp_pu_pickup_c"]:
                pu_acc += (dt_sec / 60.0) * (10.0 ** ((t_prod - rec["past_par_x"]) / rec["past_par_z"]))
            t_profile.append(t_prod)
            pu_profile.append(pu_acc)

    return np.array(t_profile), np.array(pu_profile), pu_acc, t_prod


def generate_optimal_recipe_setpoints(
    rec: dict,
    zone_lengths_m: np.ndarray,
    speed_ms: float,
    initial_zone_temps: np.ndarray,
    active_pasteur_indices: list[int],
    cooling_indices: list[int],
    max_product_temp_c: float = 63.5,
) -> dict:
    """Optimiza los setpoints de zonas de pasteurización y enfriamiento para cumplir UP y T_descarga."""
    opt_indices = active_pasteur_indices + cooling_indices
    x0 = initial_zone_temps[opt_indices].copy()
    bounds = [(49.0, 74.0) for _ in active_pasteur_indices] + [(18.0, 45.0) for _ in cooling_indices]

    def objective(x):
        z_temps = initial_zone_temps.copy()
        z_temps[opt_indices] = x
        t_prof, _, pu_final, t_out = simulate_tunnel(z_temps, zone_lengths_m, speed_ms, rec)

        loss_pu = 10.0 * (pu_final - rec["setpoint_pu"]) ** 2
        loss_out = 5.0 * max(0.0, t_out - rec["discharge_temp_c"]) ** 2
        loss_peak = 20.0 * max(0.0, float(np.max(t_prof)) - max_product_temp_c) ** 2
        # Penalización suave por gradiente brusco entre zonas contiguas (choque térmico / vapor)
        loss_smooth = 0.05 * float(np.sum(np.diff(z_temps) ** 2))
        return loss_pu + loss_out + loss_peak + loss_smooth

    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
    best_temps = initial_zone_temps.copy()
    best_temps[opt_indices] = np.round(res.x, 1)
    t_prof, pu_prof, pu_final, t_out = simulate_tunnel(best_temps, zone_lengths_m, speed_ms, rec)

    return {
        "zone_setpoints_c": best_temps,
        "predicted_pu": round(float(pu_final), 2),
        "predicted_discharge_c": round(float(t_out), 2),
        "predicted_peak_c": round(float(np.max(t_prof)), 2),
        "t_profile": t_prof,
        "pu_profile": pu_prof,
    }
