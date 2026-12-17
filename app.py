import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import json

st.set_page_config(
    page_title="Wireless Network & Antenna Monitor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Professional Engineering NOC Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp {
        background-color: #070b12;
        background-image:
          linear-gradient(rgba(56, 189, 248, 0.04) 1px, transparent 1px),
          linear-gradient(90deg, rgba(56, 189, 248, 0.04) 1px, transparent 1px),
          radial-gradient(circle at 80% 10%, rgba(14, 165, 233, 0.08), transparent 40%);
        background-size: 32px 32px, 32px 32px, 100% 100%;
        color: #e2e8f0;
      }

      section[data-testid="stSidebar"] {
        background-color: #0b111d !important;
        border-right: 1px solid #1e293b;
      }

      .block-container {
        padding-top: 4.2rem !important;
        padding-bottom: 2rem !important;
      }

      section.main, [data-testid="stAppViewContainer"] {
        overflow-y: auto !important;
      }

      .noc-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 14px 20px;
        margin-bottom: 14px;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(11, 17, 29, 0.96));
        border: 1px solid #1e293b;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
      }

      .noc-title {
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        color: #f8fafc;
        margin: 0;
      }

      .noc-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.8px;
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 5px 12px;
        border-radius: 999px;
      }

      .noc-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22c55e;
        box-shadow: 0 0 8px #22c55e;
      }

      .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 4px;
      }

      .stTabs [data-baseweb="tab"] {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid #1e293b;
        border-radius: 8px 8px 0 0;
        color: #94a3b8;
        font-weight: 600;
        padding: 8px 18px;
      }

      .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.12) !important;
        border-color: #38bdf8 !important;
        color: #f8fafc !important;
      }

      div[data-testid="stAlert"] {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid #1e293b;
        border-radius: 10px;
      }

      .stDownloadButton button {
        background: linear-gradient(135deg, #0284c7, #0369a1);
        color: #ffffff;
        border: 1px solid #38bdf8;
        border-radius: 8px;
        font-weight: 600;
      }
      .stDownloadButton button:hover {
        background: linear-gradient(135deg, #0ea5e9, #0284c7);
      }

      #MainMenu, footer { visibility: hidden; }
    </style>

    <div class="noc-header">
      <div class="noc-title">Wireless Network &amp; Antenna Monitor</div>
      <div class="noc-badge"><span class="noc-dot"></span> LIVE TELEMETRY</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.markdown("### Antenna Configuration")
antenna_type = st.sidebar.selectbox(
    "Antenna Type",
    ["Microstrip Patch (Directional)", "Dipole (Omnidirectional)", "Sector Antenna (High-Gain)"],
)
frequency_ghz = st.sidebar.selectbox("Frequency (GHz)", [2.4, 3.5, 5.8], index=0)
tx_power_dbm = st.sidebar.slider("Transmit Power (dBm)", 10, 30, 20, step=1)
scenario = st.sidebar.selectbox(
    "Fault Scenario",
    [
        "Auto-Mix Random Faults",
        "Normal Operation",
        "Antenna Misalignment / Coverage Drop",
        "RF Interference",
        "Network Congestion",
    ],
    index=0,
)
tilt_angle = st.sidebar.slider("Misalignment Tilt (°)", -60, 60, 0, step=5)

st.sidebar.markdown("---")
st.sidebar.markdown("### Alert Thresholds")
sig_thresh = st.sidebar.slider("Min Signal Strength (dBm)", -100, -45, -80)
snr_thresh = st.sidebar.slider("Min SNR (dB)", 0, 25, 14)
loss_thresh = st.sidebar.slider("Max Packet Loss (%)", 1.0, 20.0, 5.0, step=0.5)
lat_thresh = st.sidebar.slider("Max Latency (ms)", 20, 200, 80, step=5)
z_thresh = st.sidebar.slider("Z-Score Threshold (σ)", 1.5, 4.0, 2.5, step=0.1)

st.sidebar.markdown("---")
st.sidebar.markdown("### Stream Control")
scroll_speed = st.sidebar.slider("Wave Speed", 1, 5, 2)

# ---------------------------------------------------------
# Realistic Link Budget Baseline (50 m)
# ---------------------------------------------------------
gain_map = {
    "Microstrip Patch (Directional)": 8.0,
    "Dipole (Omnidirectional)": 2.15,
    "Sector Antenna (High-Gain)": 14.0,
}
base_gain_dbi = gain_map[antenna_type]

fspl_50m = 20 * np.log10(50) + 20 * np.log10(frequency_ghz * 1e9) - 147.55
baseline_rssi = tx_power_dbm + base_gain_dbi - fspl_50m - 18.0
baseline_snr = max(16.0, baseline_rssi + 90.0)

tilt_loss_db = 0.0
if antenna_type != "Dipole (Omnidirectional)":
    tilt_loss_db = min(22.0, (abs(tilt_angle) / 60.0) ** 1.4 * 22.0)

eff_sig_base = baseline_rssi - tilt_loss_db
eff_snr_base = baseline_snr - tilt_loss_db * 0.85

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
# Snapshot Dataset for Alerts Log & CSV
# ---------------------------------------------------------
rng = np.random.default_rng(42)
n_points = 120
timestamps = pd.date_range(end=pd.Timestamp.now().floor("s"), periods=n_points, freq="5s")

signal = eff_sig_base + rng.normal(0, 1.5, n_points)
snr = eff_snr_base + rng.normal(0, 1.1, n_points)
packet_loss = np.clip(0.9 + rng.normal(0, 0.35, n_points), 0.1, 100.0)
latency = np.clip(28.0 + rng.normal(0, 4.0, n_points), 8.0, 500.0)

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
    packet_loss
