def build_combined_chart(
    df_prof: pd.DataFrame,
    zone_temps: np.ndarray,
    zone_lengths_m: np.ndarray,
    target_pu: float,
    max_peak_c: float,
    title_text: str,
):
    plt.style.use("dark_background")
    fig, ax1 = plt.subplots(figsize=(11, 4.5), dpi=110)
    fig.patch.set_facecolor("#111317")
    ax1.set_facecolor("#111317")

    # Barras azules por cámara (setpoints)
    x_pos = 0.0
    for idx, (sp_c, z_len) in enumerate(zip(zone_temps, zone_lengths_m), start=1):
        ax1.bar(
            x_pos,
            float(sp_c),
            width=float(z_len),
            align="edge",
            color="#1d6ff2",
            alpha=0.35,
            edgecolor="#3b82f6",
            linewidth=1.0,
            label="Temp. Cámara (Setpoint)" if idx == 1 else "_nolegend_",
        )
        x_pos += float(z_len)

    # Curva roja de Temperatura de la botella
    ax1.plot(
        df_prof["Distancia (m)"],
        df_prof["Temperatura de la botella"],
        color="#ff2b2b",
        linewidth=2.6,
        label="Temperatura de la botella",
    )

    # Línea de referencia de temperatura máxima
    ax1.axhline(
        float(max_peak_c),
        color="#ffa500",
        linestyle="--",
        linewidth=1.2,
        label=f"Máx. Temp: {max_peak_c:.1f} °C",
    )

    ax1.set_xlabel("Distancia del Túnel (m)", color="#d1d5db")
    ax1.set_ylabel("Temperatura (°C)", color="#d1d5db")
    ax1.tick_params(colors="#d1d5db")
    ax1.grid(axis="y", color="#2a2f3a", linestyle=":", linewidth=0.7)

    # Eje secundario derecho: UPs Acumuladas con área translúcida amarilla
    ax2 = ax1.twinx()
    ax2.fill_between(
        df_prof["Distancia (m)"],
        0.0,
        df_prof["UPs Acumuladas"],
        color="#e6d619",
        alpha=0.28,
        label="UPs Acumuladas",
    )
    ax2.plot(
        df_prof["Distancia (m)"],
        df_prof["UPs Acumuladas"],
        color="#f5e027",
        linewidth=2.0,
    )
    ax2.axhline(
        float(target_pu),
        color="#2ecc71",
        linestyle="--",
        linewidth=1.2,
        label=f"Obj: {target_pu:.1f} UP",
    )
    ax2.set_ylabel("UPs Acumuladas", color="#f5e027")
    ax2.tick_params(axis="y", colors="#f5e027")
    ax2.set_ylim(bottom=0.0)

    ax1.set_title(title_text, color="#f9fafb", fontsize=12, pad=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper right",
        frameon=True,
        facecolor="#181b20",
        edgecolor="#2d333b",
        fontsize=8.5,
    )

    fig.tight_layout()
    return fig
