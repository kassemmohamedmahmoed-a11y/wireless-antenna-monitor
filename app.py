import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Wireless Network & Antenna Monitor",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Wireless Network & Antenna Monitor")
st.caption(
    "Rule-Based & Statistical Anomaly Detection (No AI) — مع محاكاة تفاعلية لـ Radiation Pattern وتغطية الأنتنة"
)

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("⚙️ Antenna & Scenario Settings")

antenna_type = st.sidebar.selectbox(
    "Antenna Type",
    ["Microstrip Patch (Directional)", "Dipole (Omnidirectional)", "Sector Antenna (High-Gain)"],
)

frequency_ghz = st.sidebar.selectbox("Operating Frequency (GHz)", [2.4, 3.5, 5.8], index=0)
tx_power_dbm = st.sidebar.slider("Transmit Power (dBm)", min_value=10, max_value=30, value=20, step=1)

scenario = st.sidebar.selectbox(
    "Fault Scenario",
    [
        "Mixed Faults (All Scenarios)",
        "Normal Operation",
        "Antenna Misalignment / Coverage Drop",
        "RF Interference",
        "Network Congestion",
    ],
)

tilt_angle = st.sidebar.slider("Simulated Misalignment Tilt (°)", -60, 60, 0, step=5)

st.sidebar.markdown("---")
st.sidebar.header("🚨 Detection Thresholds (No AI)")
sig_thresh = st.sidebar.slider("Min Signal Strength (dBm)", -100, -50, -82)
snr_thresh = st.sidebar.slider("Min SNR (dB)", 0, 25, 12)
loss_thresh = st.sidebar.slider("Max Packet Loss (%)", 1.0, 20.0, 5.0, step=0.5)
lat_thresh = st.sidebar.slider("Max Latency (ms)", 20, 200, 80, step=5)
z_thresh = st.sidebar.slider("Z-Score Threshold (σ)", 1.5, 4.0, 2.5, step=0.1)

# ---------------------------------------------------------
# Antenna Gain & Baseline Parameters
# ---------------------------------------------------------
gain_map = {
    "Microstrip Patch (Directional)": 8.0,
    "Dipole (Omnidirectional)": 2.15,
    "Sector Antenna (High-Gain)": 14.0,
}
base_gain_dbi = gain_map[antenna_type]

# Free-space path loss adjustment for baseline link (distance ~50 m)
fspl_50m = 20 * np.log10(50) + 20 * np.log10(frequency_ghz * 1e9) - 147.55
# Normalized healthy baseline received power around -62 to -72 dBm
baseline_rssi = tx_power_dbm + base_gain_dbi - fspl_50m + 18.0
baseline_snr = max(18.0, baseline_rssi + 92.0)

# ---------------------------------------------------------
# Data Generation (Synthetic Time-Series)
# ---------------------------------------------------------
rng = np.random.default_rng(42)
n_points = 120
timestamps = pd.date_range(end=pd.Timestamp.now().floor("min"), periods=n_points, freq="min")

signal = baseline_rssi + rng.normal(0, 1.8, n_points)
snr = baseline_snr + rng.normal(0, 1.2, n_points)
packet_loss = np.clip(0.8 + rng.normal(0, 0.35, n_points), 0.1, 100.0)
latency = np.clip(28.0 + rng.normal(0, 4.0, n_points), 10.0, 500.0)

# Inject tilt degradation across the scenario if user rotates antenna
tilt_loss_db = 0.0
if antenna_type != "Dipole (Omnidirectional)":
    tilt_loss_db = min(22.0, (abs(tilt_angle) / 60.0) ** 1.4 * 22.0)
signal -= tilt_loss_db
snr -= tilt_loss_db * 0.85

# Inject faults based on scenario
if scenario == "Antenna Misalignment / Coverage Drop":
    signal[45:75] -= rng.uniform(16, 24, 30)
    snr[45:75] -= rng.uniform(12, 18, 30)
    packet_loss[45:75] += rng.uniform(6, 14, 30)
    latency[45:75] += rng.uniform(25, 55, 30)
elif scenario == "RF Interference":
    snr[40:70] -= rng.uniform(13, 19, 30)
    packet_loss[40:70] += rng.uniform(5, 11, 30)
    latency[40:70] += rng.uniform(15, 35, 30)
elif scenario == "Network Congestion":
    latency[50:85] += rng.uniform(65, 120, 35)
    packet_loss[50:85] += rng.uniform(7, 15, 35)
elif scenario == "Mixed Faults (All Scenarios)":
    # Fault 1: Misalignment / Signal Drop
    signal[20:38] -= rng.uniform(16, 22, 18)
    snr[20:38] -= rng.uniform(12, 17, 18)
    packet_loss[20:38] += rng.uniform(5, 12, 18)
    # Fault 2: RF Interference
    snr[55:72] -= rng.uniform(13, 18, 17)
    packet_loss[55:72] += rng.uniform(5, 10, 17)
    # Fault 3: Network Congestion
    latency[88:108] += rng.uniform(65, 115, 20)
    packet_loss[88:108] += rng.uniform(6, 13, 20)

df = pd.DataFrame(
    {
        "Timestamp": timestamps,
        "Signal_Strength_dBm": np.round(signal, 2),
        "SNR_dB": np.round(snr, 2),
        "Packet_Loss_pct": np.round(np.clip(packet_loss, 0, 100), 2),
        "Latency_ms": np.round(np.clip(latency, 5, 500), 2),
    }
)

# ---------------------------------------------------------
# Rule-Based + Statistical (Z-Score) Anomaly Detection
# ---------------------------------------------------------
window = 15
for col in ["Signal_Strength_dBm", "SNR_dB", "Packet_Loss_pct", "Latency_ms"]:
    rolling_mean = df[col].rolling(window=window, min_periods=5).mean()
    rolling_std = df[col].rolling(window=window, min_periods=5).std().replace(0, np.nan)
    df[f"{col}_Z"] = ((df[col] - rolling_mean) / rolling_std).fillna(0.0).abs()

def classify_row(row):
    sig_bad = row["Signal_Strength_dBm"] < sig_thresh
    snr_bad = row["SNR_dB"] < snr_thresh
    loss_bad = row["Packet_Loss_pct"] > loss_thresh
    lat_bad = row["Latency_ms"] > lat_thresh
    z_bad = (
        row["Signal_Strength_dBm_Z"] > z_thresh
        or row["SNR_dB_Z"] > z_thresh
        or row["Packet_Loss_pct_Z"] > z_thresh
        or row["Latency_ms_Z"] > z_thresh
    )

    if sig_bad and snr_bad:
        return "Anomaly", "Weak Signal / Antenna Misalignment"
    if (not sig_bad) and snr_bad:
        return "Anomaly", "RF Interference (Good Signal, Low SNR)"
    if (not sig_bad) and (not snr_bad) and (loss_bad or lat_bad):
        return "Anomaly", "Network Congestion (High Loss/Latency)"
    if sig_bad or loss_bad or lat_bad:
        return "Anomaly", "Threshold Violation"
    if z_bad:
        return "Anomaly", "Statistical Spike (Z-Score)"
    return "Normal", "Healthy Operation"

results = df.apply(classify_row, axis=1)
df["Status"] = [r[0] for r in results]
df["Probable_Cause"] = [r[1] for r in results]

anomalies_df = df[df["Status"] == "Anomaly"].copy()
active_fault_ratio = len(anomalies_df) / len(df)
gain_penalty_db = min(10.0, active_fault_ratio * 15.0 + tilt_loss_db * 0.4)

# ---------------------------------------------------------
# KPI Summary Cards
# ---------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Avg Signal Strength", f"{df['Signal_Strength_dBm'].mean():.1f} dBm")
c2.metric("Avg SNR", f"{df['SNR_dB'].mean():.1f} dB")
c3.metric("Avg Packet Loss", f"{df['Packet_Loss_pct'].mean():.2f} %")
c4.metric("Avg Latency", f"{df['Latency_ms'].mean():.1f} ms")
c5.metric("Detected Anomalies", f"{len(anomalies_df)} / {len(df)}")

# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Network Metrics & Anomalies",
        "📶 Antenna Radiation Pattern (2D & 3D)",
        "🗺️ 2D Coverage Map",
        "🚨 Alerts Log & Dataset",
    ]
)

# ---------- TAB 1: TIME SERIES ----------
with tab1:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Signal Strength (dBm)",
            "SNR (dB)",
            "Packet Loss (%)",
            "Latency (ms)",
        ),
    )

    metrics = [
        ("Signal_Strength_dBm", sig_thresh, 1, 1, "#1f77b4"),
        ("SNR_dB", snr_thresh, 1, 2, "#2ca02c"),
        ("Packet_Loss_pct", loss_thresh, 2, 1, "#ff7f0e"),
        ("Latency_ms", lat_thresh, 2, 2, "#9467bd"),
    ]

    for col, thresh, r, c, color in metrics:
        fig.add_trace(
            go.Scatter(
                x=df["Timestamp"],
                y=df[col],
                mode="lines",
                name=col,
                line=dict(color=color, width=2),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=anomalies_df["Timestamp"],
                y=anomalies_df[col],
                mode="markers",
                name="Anomaly",
                marker=dict(color="red", size=6, symbol="circle"),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        fig.add_hline(
            y=thresh,
            line_dash="dash",
            line_color="red",
            row=r,
            col=c,
        )

    fig.update_layout(height=600, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)

# ---------- TAB 2: 2D & 3D RADIATION PATTERN ----------
with tab2:
    st.subheader(f"{antenna_type} — {frequency_ghz} GHz")
    col_2d, col_3d = st.columns(2)

    theta_deg = np.linspace(0, 360, 361)
    theta_rad = np.deg2rad(theta_deg)

    def calc_pattern(angle_rad, ant_type, shift_deg=0.0):
        a = angle_rad - np.deg2rad(shift_deg)
        if ant_type == "Microstrip Patch (Directional)":
            pat = np.maximum(0.0, np.cos(a)) ** 2.2
            return pat * 0.92 + 0.08
        elif ant_type == "Dipole (Omnidirectional)":
            return np.full_like(a, 0.95)
        else:  # Sector Antenna
            pat = np.maximum(0.0, np.cos(a)) ** 4.5
            return pat * 0.95 + 0.05

    healthy_r = calc_pattern(theta_rad, antenna_type, shift_deg=0.0) * base_gain_dbi
    degraded_factor = max(0.35, 1.0 - (gain_penalty_db / 18.0))
    current_r = calc_pattern(theta_rad, antenna_type, shift_deg=tilt_angle) * base_gain_dbi * degraded_factor

    with col_2d:
        fig_polar = go.Figure()
        fig_polar.add_trace(
            go.Scatterpolar(
                r=healthy_r,
                theta=theta_deg,
                mode="lines",
                name="Healthy Baseline",
                line=dict(color="#1f77b4", dash="dash", width=2),
            )
        )
        fig_polar.add_trace(
            go.Scatterpolar(
                r=current_r,
                theta=theta_deg,
                mode="lines",
                fill="toself",
                fillcolor="rgba(255, 99, 71, 0.25)",
                name="Current State",
                line=dict(color="tomato", width=2.5),
            )
        )
        fig_polar.update_layout(
            title="2D Azimuth Radiation Pattern (Relative Gain)",
            polar=dict(radialaxis=dict(visible=True)),
            height=450,
            margin=dict(l=30, r=30, t=50, b=30),
        )
        st.plotly_chart(fig_polar, use_container_width=True)

    with col_3d:
        th = np.linspace(0, np.pi, 60)
        ph = np.linspace(0, 2 * np.pi, 60)
        TH, PH = np.meshgrid(th, ph)

        if antenna_type == "Dipole (Omnidirectional)":
            R = (np.sin(TH) ** 1.2) * degraded_factor
        elif antenna_type == "Microstrip Patch (Directional)":
            R = (np.maximum(0.0, np.cos(TH - np.deg2rad(tilt_angle))) ** 2.0) * degraded_factor
        else:
            R = (np.maximum(0.0, np.cos(TH - np.deg2rad(tilt_angle))) ** 4.0) * degraded_factor

        X = R * np.sin(TH) * np.cos(PH)
        Y = R * np.sin(TH) * np.sin(PH)
        Z = R * np.cos(TH)

        fig_3d = go.Figure(
            data=[
                go.Surface(
                    x=X,
                    y=Y,
                    z=Z,
                    surfacecolor=R,
                    colorscale="Turbo",
                    showscale=False,
                )
            ]
        )
        fig_3d.update_layout(
            title="3D Radiation Lobe Shape",
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y",
                zaxis_title="Z",
            ),
            height=450,
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    st.info(
        f"**Effective Gain Penalty:** `{gain_penalty_db:.2f} dB` | "
        f"**Misalignment Tilt:** `{tilt_angle}°` | "
        "غيّر زاوية الـ Tilt أو نوع العطل من القائمة الجانبية عشان تشوف تأثيره على شكل الإشعاع."
    )

# ---------- TAB 3: 2D COVERAGE HEATMAP ----------
with tab3:
    st.subheader("2D Signal Coverage Heatmap (100m × 100m Area)")
    grid = np.linspace(-50, 50, 81)
    XX, YY = np.meshgrid(grid, grid)
    dist = np.sqrt(XX**2 + YY**2)
    dist = np.maximum(dist, 2.0)
    angles = np.arctan2(YY, XX)

    dir_pat = calc_pattern(angles, antenna_type, shift_deg=tilt_angle)
    eff_gain = base_gain_dbi * dir_pat - gain_penalty_db
    path_loss_grid = 20 * np.log10(dist) + 20 * np.log10(frequency_ghz * 1e9) - 147.55
    rssi_grid = tx_power_dbm + eff_gain - path_loss_grid + 18.0
    rssi_grid = np.clip(rssi_grid, -110, -30)

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=rssi_grid,
            x=grid,
            y=grid,
            colorscale="Viridis",
            colorbar=dict(title="RSSI (dBm)"),
        )
    )
    fig_hm.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            text=["Antenna"],
            textposition="top center",
            marker=dict(color="red", size=12, symbol="x"),
            showlegend=False,
        )
    )
    fig_hm.update_layout(
        xaxis_title="X Position (m)",
        yaxis_title="Y Position (m)",
        height=520,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# ---------- TAB 4: ALERTS LOG & DATASET ----------
with tab4:
    st.subheader(f"Detected Alerts ({len(anomalies_df)} events)")
    if len(anomalies_df) > 0:
        st.dataframe(
            anomalies_df[
                [
                    "Timestamp",
                    "Signal_Strength_dBm",
                    "SNR_dB",
                    "Packet_Loss_pct",
                    "Latency_ms",
                    "Probable_Cause",
                ]
            ].sort_values("Timestamp", ascending=False),
            use_container_width=True,
        )
    else:
        st.success("No anomalies detected under current thresholds!")

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full Dataset (CSV)",
        data=csv_data,
        file_name="wireless_network_antenna_dataset.csv",
        mime="text/csv",
    )
