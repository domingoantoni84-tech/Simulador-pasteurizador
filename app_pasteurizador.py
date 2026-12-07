def build_interactive_chart(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
):
    # Muestreo ligero para movimiento suave del puntero
    step_stride = max(1, len(df_prof) // 250)
    df_sub = df_prof.iloc[::step_stride].copy()
    if len(df_prof) > 0 and (df_sub.empty or df_sub.iloc[-1]["Distancia (m)"] != df_prof.iloc[-1]["Distancia (m)"]):
        df_sub = pd.concat([df_sub, df_prof.iloc[[-1]]], ignore_index=True)

    # Bloques azules por cámara
    cam_rows = []
    x_pos = 0.0
    for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        x_next = x_pos + float(z_len)
        cam_rows.append({
            "Cámara": f"Cámara {idx}",
            "x0": round(x_pos, 2),
            "x1": round(x_next, 2),
            "Setpoint_Camara": float(sp_c),
        })
        x_pos = x_next
    df_cam = pd.DataFrame(cam_rows)

    max_temp_val = max(
        float(df_sub["Temp. Cámara (Setpoint)"].max()) if not df_sub.empty else 65.0,
        float(df_sub["Temperatura de la botella"].max()) if not df_sub.empty else 65.0,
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
            y=alt.Y("Setpoint_Camara:Q", title="Temperatura (°C)", scale=alt.Scale(domain=[0, max_temp_val * 1.06])),
            y2=alt.datum(0),
            tooltip=[
                alt.Tooltip("Cámara:N", title="Cámara"),
                alt.Tooltip("Setpoint_Camara:Q", title="Setpoint Cámara (°C)", format=".1f"),
                alt.Tooltip("x0:Q", title="Inicio (m)", format=".2f"),
                alt.Tooltip("x1:Q", title="Fin (m)", format=".2f"),
            ],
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
            y=alt.Y("Temperatura de la botella:Q", scale=alt.Scale(domain=[0, max_temp_val * 1.06])),
        )
    )

    puntos_activos = (
        alt.Chart(df_sub)
        .mark_circle(size=75, color="#ffffff", stroke="#ff2b2b", strokeWidth=2)
        .encode(
            x=alt.X("Distancia (m):Q"),
            y=alt.Y("Temperatura de la botella:Q"),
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

    guia_vertical = (
        alt.Chart(df_sub)
        .mark_rule(color="#9ca3af", strokeDash=[3, 3], strokeWidth=1.2)
        .encode(
            x=alt.X("Distancia (m):Q"),
            opacity=alt.condition(hover, alt.value(0.85), alt.value(0.0)),
            tooltip=[
                alt.Tooltip("Distancia (m):Q", title="Distancia (m)", format=".2f"),
                alt.Tooltip("Temp. Cámara (Setpoint):Q", title="Setpoint Cámara (°C)", format=".1f"),
                alt.Tooltip("Temperatura de la botella:Q", title="Temperatura de la botella (°C)", format=".2f"),
                alt.Tooltip("UPs Acumuladas:Q", title="UPs Acumuladas", format=".2f"),
            ],
        )
        .add_params(hover)
    )

    ref_df = pd.DataFrame({
        "y_max_t": [float(max_peak_c)],
        "y_obj_pu": [target_pu_escalado],
    })
    max_temp_rule = alt.Chart(ref_df).mark_rule(color="#ffa500", strokeDash=[5, 4], strokeWidth=1.4).encode(y="y_max_t:Q")
    target_pu_rule = alt.Chart(ref_df).mark_rule(color="#2ecc71", strokeDash=[5, 4], strokeWidth=1.4).encode(y="y_obj_pu:Q")

    return (
        alt.layer(
            camaras_bars,
            pu_area,
            botella_line,
            max_temp_rule,
            target_pu_rule,
            puntos_pu,
            puntos_activos,
            guia_vertical,
        )
        .properties(title=title_text, height=440)
    )
