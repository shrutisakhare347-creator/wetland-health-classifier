# utils.py
# Helper functions for the Streamlit app

import plotly.graph_objects as go

def get_threat_breakdown(agri_runoff, urban_pressure, drainage_conversion,
                          invasive_species, climate_water_stress):
    """
    Returns a plotly bar chart showing each threat factor's contribution.
    The weights match the threat_score formula used in generate_data.py.
    """
    # Weighted contributions (weight x value)
    threats = {
        "Agricultural Runoff":    0.30 * agri_runoff,
        "Urban Pressure":         0.25 * urban_pressure,
        "Drainage Conversion":    0.20 * drainage_conversion,
        "Invasive Species":       0.10 * invasive_species,
        "Climate Water Stress":   0.15 * climate_water_stress,
    }

    # Color each bar by severity
    colors = []
    for v in threats.values():
        if v < 10:
            colors.append("#2ecc71")   # green = low threat
        elif v < 20:
            colors.append("#f39c12")   # orange = medium
        else:
            colors.append("#e74c3c")   # red = high threat

    fig = go.Figure(go.Bar(
        x=list(threats.values()),
        y=list(threats.keys()),
        orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}" for v in threats.values()],
        textposition="outside"
    ))

    fig.update_layout(
        title="Threat Factor Breakdown",
        xaxis_title="Weighted Contribution to Threat Score",
        yaxis_title="",
        height=350,
        margin=dict(l=20, r=40, t=50, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def get_health_color(health_class):
    """Returns a color based on health class."""
    colors = {
        "Healthy":  "#2ecc71",
        "At Risk":  "#f39c12",
        "Degraded": "#e74c3c"
    }
    return colors.get(health_class, "#95a5a6")


def get_health_emoji(health_class):
    """Returns an emoji based on health class."""
    emojis = {
        "Healthy":  "🟢",
        "At Risk":  "🟡",
        "Degraded": "🔴"
    }
    return emojis.get(health_class, "⚪")