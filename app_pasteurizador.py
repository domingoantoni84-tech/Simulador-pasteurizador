def build_combined_chart(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
):
    # Tabla de bloques por cámara para dibujar franjas/barras azules nítidas
    cam_rows = []
    x_curr = 0.0
    for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        x_next = x_curr + float(z_len)
        cam_rows.append({
            "Cámara": f"Cámara {idx}",
            "x0": round(x_curr, 3),
            "x1": round(x_next, 3),
            "y0": 0.0,
            "Setpoint Cámara (°C)": float(sp_c),
        })
        x_curr = x_next
    df_cam = pd.DataFrame(cam_rows)

    # Escala común para temperaturas y UPs en el mismo rango visual o doble eje limpio
    max_temp_val = max(
        float(df_prof["Temp. Cámara (Setpoint)"].max()),
        float(df_prof["Temperatura de la botella"].max()),
        float(max_peak_c),
        65.0,
    )
    max_pu_val = max(float(df_prof["UPs Acumuladas"].max()), float(target_pu), 1.0)

    df_plot = df_prof.copy()
    # Escalamos UPs al rango de temperatura para que compartan el mismo eje izquierdo
    # y mostramos el valor real de UPs en el tooltip
    df_plot["UP_escalada"] = (df_plot["UPs Acumuladas"] / max_pu_val) * max_temp_val
    target_pu_escalado = (float(target_pu) / max_pu_val) * max_temp_val

    df_cam["y_top"] = df_cam["Setpoint Cámara (°C)"]

    camaras_rect = (
        alt.Chart(df_cam)
        .mark_rect(color="#1d6ff2", opacity=0.26, stroke="#1d6ff2", strokeWidth=1.2)
        .encode(
            x=alt.X("x0:Q", title="Distancia del Túnel (m)"),
            x2="x1:Q",
            y=alt.Y("y_top:Q", title="Temperatura (°C)", scale=alt.Scale(domain=[0, max_temp_val * 1.05])),
            y2=alt.datum(0),
            tooltip=[
                alt.Tooltip("Cámara:N", title="Cámara"),
                alt.Tooltip("Setpoint Cámara (°C):Q", title="Setpoint Cámara (°C)", format=".1f"),
                alt.Tooltip("x0:Q", title="Inicio (m)", format=".2f"),
                alt.Tooltip("x1:Q", title="Fin (m)", format=".2f"),
            ],
        )
    )

    pu_area = (
        alt.Chart(df_plot)
        .mark_area(
            color="#e6d619",
            fillOpacity=0.28,
            line={"color": "#f5e027", "strokeWidth": 2.5},
        )
        .encode(
            x=alt.X("Distancia (m):Q"),
            y=alt.Y("UP_escalada:Q", scale=alt.Scale(domain=[0, max_temp_val * 1.05])),
            tooltip=[
                alt.Tooltip("Distancia (m):Q", format=".2f"),
                alt.Tooltip("Cámara:N"),
                alt.Tooltip("Temp. Cámara (Setpoint):Q", title="Setpoint Cámara (°C)", format=".1f"),
                alt.Tooltip("Temperatura de la botella:Q", title="Temperatura de la botella (°C)", format=".2f"),
                alt.Tooltip("UPs Acumuladas:Q", title="UPs Acumuladas", format=".2f"),
            ],
        )
    )

    botella_line = (
        alt.Chart(df_plot)
        .mark_line(color="#ff2b2b", strokeWidth=3)
        .encode(
            x=alt.X("Distancia (m):Q"),
            y=alt.Y("Temperatura de la botella:Q", scale=alt.Scale(domain=[0, max_temp_val * 1.05])),
            tooltip=[
                alt.Tooltip("Distancia (m):Q", format=".2f"),
                alt.Tooltip("Cámara:N"),
                alt.Tooltip("Temp. Cámara (Setpoint):Q", title="Setpoint Cámara (°C)", format=".1f"),
                alt.Tooltip("Temperatura de la botella:Q", title="Temperatura de la botella (°C)", format=".2f"),
                alt.Tooltip("UPs Acumuladas:Q", title="UPs Acumuladas", format=".2f"),
            ],
        )
    )

    ref_df = pd.DataFrame({
        "y_max_t": [float(max_peak_c)],
        "y_obj_pu": [target_pu_escalado],
    })
    max_temp_rule = (
        alt.Chart(ref_df)
        .mark_rule(color="#ffa500", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(y="y_max_t:Q")
    )
    target_pu_rule = (
        alt.Chart(ref_df)
        .mark_rule(color="#2ecc71", strokeDash=[5, 4], strokeWidth=1.5)
        .encode(y="y_obj_pu:Q")
    )

    return (
        alt.layer(camaras_rect, pu_area, botella_line, max_temp_rule, target_pu_rule)
        .properties(title=title_text, height=440)
        .interactive()
    )
