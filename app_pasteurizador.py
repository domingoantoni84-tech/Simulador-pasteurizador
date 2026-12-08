import plotly.graph_objects as go


def build_plotly_chart(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
    cursor_dist_m: float | None = None,
):
    fig = go.Figure()

    # Bloques / barras azules por cámara (setpoint real sin NaN)
    x_pos = 0.0
    for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        x_next = x_pos + float(z_len)
        sp_val = round(float(sp_c), 1)
        fig.add_trace(
            go.Bar(
                x=[x_pos],
                y=[sp_val],
                width=[float(z_len)],
                offset=0.0,
                name="Setpoint Cámara (°C)",
                legendgroup="camaras",
                showlegend=(idx == 1),
                marker=dict(
                    color="rgba(29, 111, 242, 0.28)",
                    line=dict(color="rgba(96, 165, 250, 0.85)", width=1.0),
                ),
                hovertemplate=(
                    f"<b>Cámara {idx}</b><br>"
                    f"Tramo: {x_pos:.2f} m – {x_next:.2f} m<br>"
                    f"Setpoint Cámara: <b>{sp_val:.1f} °C</b><extra></extra>"
                ),
            )
        )
        x_pos = x_next

    # Curva roja: Temperatura de la botella
    fig.add_trace(
        go.Scatter(
            x=df_prof["Distancia (m)"],
            y=df_prof["Temperatura de la botella (°C)"],
            mode="lines",
            name="Temperatura de la botella (°C)",
            line=dict(color="#ff2b2b", width=3.0),
            customdata=np.stack(
                [
                    df_prof["Cámara"].astype(str).values,
                    df_prof["Setpoint Cámara (°C)"].astype(float).values,
                    df_prof["UPs Acumuladas"].astype(float).values,
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>Distancia: %{x:.2f} m</b> (%{customdata[0]})<br>"
                "Setpoint Cámara: <b>%{customdata[1]:.1f} °C</b><br>"
                "Temp. Botella: <b>%{y:.2f} °C</b><br>"
                "UPs Acumuladas: <b>%{customdata[2]:.2f}</b><extra></extra>"
            ),
        )
    )

    # Área amarilla translúcida: UPs Acumuladas (eje secundario y2)
    fig.add_trace(
        go.Scatter(
            x=df_prof["Distancia (m)"],
            y=df_prof["UPs Acumuladas"],
            mode="lines",
            name="UPs Acumuladas",
            yaxis="y2",
            fill="tozeroy",
            fillcolor="rgba(230, 214, 25, 0.25)",
            line=dict(color="#f5e027", width=2.2),
            customdata=np.stack(
                [
                    df_prof["Cámara"].astype(str).values,
                    df_prof["Setpoint Cámara (°C)"].astype(float).values,
                    df_prof["Temperatura de la botella (°C)"].astype(float).values,
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>Distancia: %{x:.2f} m</b> (%{customdata[0]})<br>"
                "UPs Acumuladas: <b>%{y:.2f}</b><br>"
                "Temp. Botella: <b>%{customdata[2]:.2f} °C</b><br>"
                "Setpoint Cámara: <b>%{customdata[1]:.1f} °C</b><extra></extra>"
            ),
        )
    )

    # Referencias de temperatura máxima y UPs objetivo
    fig.add_hline(
        y=float(max_peak_c),
        line_dash="dash",
        line_color="#ffa500",
        line_width=1.4,
        annotation_text=f"Máx. Temp: {float(max_peak_c):.1f} °C",
        annotation_position="top left",
    )
    fig.add_hline(
        y=float(target_pu),
        yref="y2",
        line_dash="dash",
        line_color="#2ecc71",
        line_width=1.4,
        annotation_text=f"Obj: {float(target_pu):.1f} UP",
        annotation_position="bottom right",
    )

    if cursor_dist_m is not None:
        fig.add_vline(
            x=float(cursor_dist_m),
            line_color="#38bdf8",
            line_width=2.0,
        )

    max_y1 = max(
        float(df_prof["Setpoint Cámara (°C)"].max()) if not df_prof.empty else 65.0,
        float(df_prof["Temperatura de la botella (°C)"].max()) if not df_prof.empty else 65.0,
        float(max_peak_c),
        65.0,
    )
    max_y2 = max(
        float(df_prof["UPs Acumuladas"].max()) if not df_prof.empty else 1.0,
        float(target_pu),
        1.0,
    )

    fig.update_layout(
        title=dict(text=title_text),
        height=440,
        hovermode="x unified",
        paper_bgcolor="#111317",
        plot_bgcolor="#111317",
        font=dict(color="#f9fafb"),
        xaxis=dict(
            title="Distancia del Túnel (m)",
            gridcolor="#262b34",
            zeroline=False,
        ),
        yaxis=dict(
            title="Temperatura (°C)",
            range=[0, max_y1 * 1.08],
            gridcolor="#262b34",
            zeroline=False,
        ),
        yaxis2=dict(
            title="UPs Acumuladas",
            overlaying="y",
            side="right",
            range=[0, max_y2 * 1.12],
            showgrid=False,
            zeroline=False,
            tickfont=dict(color="#f5e027"),
            titlefont=dict(color="#f5e027"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(24, 27, 32, 0.85)",
        ),
        margin=dict(l=55, r=60, t=70, b=50),
    )
    return fig
