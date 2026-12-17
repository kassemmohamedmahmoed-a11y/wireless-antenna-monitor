import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Live Wireless Network & Antenna Monitor",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Live Wireless Network & Antenna Monitor")
st.caption(
    "Real-Time Streaming Simulation — Rule-Based & Statistical Anomaly Detection (No AI)"
)

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("🔴 Live Streaming Control")
live_mode = st.sidebar.toggle("Live Mode (Real-Time)", value=True)
update_interval = st.sidebar.slider("Update Interval (seconds)", 1, 5, 2)
max_points = st.sidebar.slider("Visible Window (points)", 30, 120, 60, step=10)

if st.sidebar.button("🔄 Reset Live Data"):
    st.session_state.pop("live_df", None)
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Antenna & Scenario Settings")

antenna_type = st.sidebar.selectbox(
    "Antenna Type",
    ["Microstrip Patch (Directional)", "Dipole (Omnidirectional)", "Sector Antenna (High-Gain)"],
)
frequency_ghz = st.sidebar.selectbox("Operating Frequency (GHz)", [2.4, 3.5, 5.8], index=0)
tx_power_dbm = st.sidebar.slider("Transmit Power (dBm)", min_value=10, max_value=30, value=20, step=1)

scenario = st.sidebar.selectbox(
    "Active Fault Scenario (Live)",
    [
        "Normal Operation",
        "Auto-Mix Random Faults",
        "Antenna Misalignment / Coverage Drop",
        "RF Interference",
        "Network Congestion",
    ],
    index=1,
)

tilt_angle = st.sidebar.slider("Simulated Misalignment Tilt (°)", -60, 60, 0, step=5)

st.sidebar.markdown("---")
st.sidebar.header("🚨 Detection Thresholds (No AI)")
sig_thresh = st.sidebar.slider("Min Signal Strength (dBm)", -100, -45, -80)
snr_thresh = st.sidebar.slider("Min SNR (dB)", 0, 25, 14)
loss_thresh = st.sidebar.slider("Max Packet Loss (%)", 1.0, 20.0, 5.0, step=0.5)
lat_thresh = st.sidebar.slider("Max Latency (ms)", 20, 200, 80, step=5)
z_thresh = st.sidebar.slider("Z-Score Threshold (σ)", 1.5, 4.0, 2.5, step=0.1)

# ---------------------------------------------------------
# Antenna Gain & Realistic Link Budget Baseline (50 m)
# ---------------------------------------------------------
gain_map = {
    "Microstrip Patch (Directional)": 8.0,
    "Dipole (Omnidirectional)": 2.15,
    "Sector Antenna (High-Gain)": 14.0,
}
base_gain_dbi = gain_map[antenna_type]

fspl_50m = 20 * np.log10(50) + 20 * np.log10(frequency_ghz * 1e9) - 147.55
# Includes ~18 dB real-world fading/wall/cable loss
baseline_rssi = tx_power_dbm + base_gain_dbi - fspl_50m - 18.0
baseline_snr = max(16.0, baseline_rssi + 90.0)

tilt_loss_db = 0.0
if antenna_type != "Dipole (Omnidirectional)":
    tilt_loss_db = min(22.0, (abs(tilt_angle) / 60.0) ** 1.4 * 22.0)

def calc_pattern(angle_rad, ant_type, shift_deg=0.0):
    a = angle_rad - np.deg2rad(shift_deg)
    if ant_type == "Microstrip Patch (Directional)":
        pat = np.maximum(0.0, np.cos(a)) ** 2.2
        return pat * 0.92 + 0.08
    elif ant_type == "Dipole (Omnidirectional)":
        return np.full_like(a, 0.95)
    else:
        pat = np.maximum(0.0, np.cos(a)) ** 4.5
        return pat * 0.95 + 0.05

# ---------------------------------------------------------
# Live Sample Generator
# ---------------------------------------------------------
def generate_one_sample(timestamp=None):
    if timestamp is None:
        timestamp = pd.Timestamp.now()

    sig = baseline_rssi - tilt_loss_db + np.random.normal(0, 1.5)
    snr_val = baseline_snr - tilt_loss_db * 0.85 + np.random.normal(0, 1.1)
    loss_val = float(np.clip(0.9 + np.random.normal(0, 0.35), 0.1, 100.0))
    lat_val = float(np.clip(28.0 + np.random.normal(0, 4.0), 8.0, 500.0))

    active_sc = scenario
    if scenario == "Auto-Mix Random Faults":
        p = np.random.rand()
        if p < 0.12:
            active_sc = "Antenna Misalignment / Coverage Drop"
        elif p < 0.24:
            active_sc = "RF Interference"
        elif p < 0.36:
            active_sc = "Network Congestion"
        else:
            active_sc = "Normal Operation"

    if active_sc == "Antenna Misalignment / Coverage Drop":
        sig -= np.random.uniform(16, 24)
        snr_val -= np.random.uniform(12, 18)
        loss_val += np.random.uniform(6, 13)
        lat_val += np.random.uniform(25, 55)
    elif active_sc == "RF Interference":
        snr_val -= np.random.uniform(13, 19)
        loss_val += np.random.uniform(5, 11)
        lat_val += np.random.uniform(15, 35)
    elif active_sc == "Network Congestion":
        lat_val += np.random.uniform(65, 125)
        loss_val += np.random.uniform(7, 15)

    return {
        "Timestamp": timestamp,
        "Signal_Strength_dBm": round(float(sig), 2),
        "SNR_dB": round(float(snr_val), 2),
        "Packet_Loss_pct": round(float(np.clip(loss_val, 0, 100)), 2),
        "Latency_ms": round(float(np.clip(lat_val, 5, 500)), 2),
    }

# Initialize buffer once with 30 starting points so charts look full immediately
if "live_df" not in st.session_state:
    now = pd.Timestamp.now()
    init_rows = [
        generate_one_sample(now - pd.Timedelta(seconds=(30 - i) * update_interval))
        for i in range(30)
    ]
    st.session_state["live_df"] = pd.DataFrame(init_rows)

# ---------------------------------------------------------
# Anomaly Classification (Rule-Based + Rolling Z-Score)
# ---------------------------------------------------------
def analyze_dataframe(df_in):
    df = df_in.copy()
    window = 12
    for col in ["Signal_Strength_dBm", "SNR_dB", "Packet_Loss_pct", "Latency_ms"]:
        rmean = df[col].rolling(window=window, min_periods=4).mean()
        rstd = df[col].rolling(window=window, min_periods=4).std().replace(0, np.nan)
        df[f"{col}_Z"] = ((df[col] - rmean) / rstd).fillna(0.0).abs()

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
    return df

# ---------------------------------------------------------
# Live Updating Fragment
# ---------------------------------------------------------
@st.fragment(run_every=f"{update_interval}s" if live_mode else None)
def render_live_dashboard():
    if live_mode:
        new_row = pd.DataFrame([generate_one_sample()])
        updated = pd.concat([st.session_state["live_df"], new_row], ignore_index=True)
        st.session_state["live_df"] = updated.tail(max_points).reset_index(drop=True)

    df = analyze_dataframe(st.session_state["live_df"])
    anomalies_df = df[df["Status"] == "Anomaly"].copy()
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest

    # Status Banner
    if latest["Status"] == "Anomaly":
        st.error(
            f"🚨 **LIVE ALERT ({latest['Timestamp'].strftime('%H:%M:%S')}):** "
            f"{latest['Probable_Cause']} | "
            f"Signal: `{latest['Signal_Strength_dBm']} dBm` | "
            f"SNR: `{latest['SNR_dB']} dB` | "
            f"Loss: `{latest['Packet_Loss_pct']}%` | "
            f"Latency: `{latest['Latency_ms']} ms`"
        )
    else:
        badge = "🟢 LIVE" if live_mode else "⏸️ PAUSED"
        st.success(
            f"**{badge} ({latest['Timestamp'].strftime('%H:%M:%S')}):** "
            "Healthy Operation — جميع مؤشرات الشبكة في الحدود الطبيعية."
        )

    # KPI Cards (Latest Live Value + Delta)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Signal Strength",
        f"{latest['Signal_Strength_dBm']:.1f} dBm",
        f"{latest['Signal_Strength_dBm'] - prev['Signal_Strength_dBm']:+.1f} dB",
    )
    c2.metric(
        "SNR",
        f"{latest['SNR_dB']:.1f} dB",
        f"{latest['SNR_dB'] - prev['SNR_dB']:+.1f} dB",
    )
    c3.metric(
        "Packet Loss",
        f"{latest['Packet_Loss_pct']:.2f} %",
        f"{latest['Packet_Loss_pct'] - prev['Packet_Loss_pct']:+.2f} %",
        delta_color="inverse",
    )
    c4.metric(
        "Latency",
        f"{latest['Latency_ms']:.1f} ms",
        f"{latest['Latency_ms'] - prev['Latency_ms']:+.1f} ms",
        delta_color="inverse",
    )
    c5.metric("Anomalies in Window", f"{len(anomalies_df)} / {len(df)}")

    active_fault_ratio = len(anomalies_df) / len(df)
    gain_penalty_db = min(10.0, active_fault_ratio * 15.0 + tilt_loss_db * 0.4)

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Live Network Metrics",
            "📶 Antenna Radiation Pattern (2D & 3D)",
            "🗺️ 2D Coverage Map",
            "🚨 Alerts Log & Dataset",
        ]
    )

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
                    mode="lines+markers",
                    marker=dict(size=4, color=color),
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
                    marker=dict(color="red", size=8, symbol="circle"),
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
            fig.add_hline(y=thresh, line_dash="dash", line_color="red", row=r, col=c)

        fig.update_layout(height=580, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True, key="live_ts")

    with tab2:
        col_2d, col_3d = st.columns(2)
        theta_deg = np.linspace(0, 360, 361)
        theta_rad = np.deg2rad(theta_deg)

        healthy_r = calc_pattern(theta_rad, antenna_type, shift_deg=0.0) * base_gain_dbi
        degraded_factor = max(0.35, 1.0 - (gain_penalty_db / 18.0))
        current_r = (
            calc_pattern(theta_rad, antenna_type, shift_deg=tilt_angle)
            * base_gain_dbi
            * degraded_factor
        )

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
                    name="Live State",
                    line=dict(color="tomato", width=2.5),
                )
            )
            fig_polar.update_layout(
                title="2D Azimuth Radiation Pattern",
                height=440,
                margin=dict(l=30, r=30, t=50, b=30),
            )
            st.plotly_chart(fig_polar, use_container_width=True, key="live_polar")

        with col_3d:
            th = np.linspace(0, np.pi, 50)
            ph = np.linspace(0, 2 * np.pi, 50)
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
                height=440,
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(fig_3d, use_container_width=True, key="live_3d")

        st.info(
            f"**Live Gain Penalty:** `{gain_penalty_db:.2f} dB` | "
            f"**Tilt Angle:** `{tilt_angle}°`"
        )

    with tab3:
        grid = np.linspace(-50, 50, 71)
        XX, YY = np.meshgrid(grid, grid)
        dist = np.maximum(np.sqrt(XX**2 + YY**2), 2.0)
        angles = np.arctan2(YY, XX)

        dir_pat = calc_pattern(angles, antenna_type, shift_deg=tilt_angle)
        eff_gain = base_gain_dbi * dir_pat - gain_penalty_db
        path_loss_grid = 20 * np.log10(dist) + 20 * np.log10(frequency_ghz * 1e9) - 147.55
        rssi_grid = np.clip(tx_power_dbm + eff_gain - path_loss_grid - 18.0, -110, -30)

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
            height=500,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_hm, use_container_width=True, key="live_hm")

    with tab4:
        st.subheader(f"Live Alerts Log ({len(anomalies_df)} events in current window)")
        if len(anomalies_df) > 0:
            display_df = anomalies_df[
                [
                    "Timestamp",
                    "Signal_Strength_dBm",
                    "SNR_dB",
                    "Packet_Loss_pct",
                    "Latency_ms",
                    "Probable_Cause",
                ]
            ].sort_values("Timestamp", ascending=False)
            st.dataframe(display_df, use_container_width=True)
        else:
            st.success("No anomalies in the current live window.")

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Current Live Dataset (CSV)",
            data=csv_data,
            file_name="live_wireless_antenna_dataset.csv",
            mime="text/csv",
            key="live_csv_btn",
        )

render_live_dashboard()
