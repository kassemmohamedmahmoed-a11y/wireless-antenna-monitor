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

      div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 10px 14px;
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
# Verified CST Studio Suite 2025 Farfield Data (Phi=0.0, f=2.4 GHz)
# ---------------------------------------------------------
CST_THETA_POS = np.arange(0, 185, 5, dtype=float)
CST_DIR_POS = np.array(
    [
        6.1484042343969, 6.1143881873127, 6.0127113862927, 5.8444857950654,
        5.6115587417929, 5.3165034071993, 4.9626041342081, 4.5538351228376,
        4.0948306085550, 3.5908442307238, 3.0476951424078, 2.4716987587964,
        1.8695812613757, 1.2483795028113, 0.6154778809994, -0.022064806450722,
        -0.65677028968612, -1.2813219963006, -1.8883988635291, -2.4705647793310,
        -3.0200665818423, -3.5286335704920, -3.9873672202164, -4.3871620071853,
        -4.7183703606875, -4.9735219368078, -5.1480079237910, -5.2420211861981,
        -5.2616236418570, -5.2186730939807, -5.1295316825393, -5.0129696745864,
        -4.8879083059885, -4.7715299784125, -4.6779877133133, -4.6176797450899,
        -4.5969210293075,
    ],
    dtype=float,
)

# Full -180 to +180 symmetric pattern (73 exact CST points)
CST_THETA_FULL = np.concatenate([-CST_THETA_POS[:0:-1], CST_THETA_POS])
CST_DIR_FULL = np.concatenate([CST_DIR_POS[:0:-1], CST_DIR_POS])

CST_RAD_EFF_DB = -3.183
CST_TOT_EFF_DB = -4.370
CST_DIRECTIVITY_DBI = 6.148
CST_REALIZED_GAIN_DBI = CST_DIRECTIVITY_DBI + CST_TOT_EFF_DB  # 1.778 dBi
CST_IEEE_GAIN_DBI = CST_DIRECTIVITY_DBI + CST_RAD_EFF_DB      # 2.965 dBi
CST_MESH_CELLS = 202_500

def cst_directivity_at_deg(angles_deg):
    """Wrap angles to [-180, 180] and interpolate exact CST Phi=0.0 directivity (dBi)."""
    wrapped = ((angles_deg + 180.0) % 360.0) - 180.0
    return np.interp(wrapped, CST_THETA_FULL, CST_DIR_FULL)

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.markdown("### Antenna Configuration")
antenna_type = st.sidebar.selectbox(
    "Antenna Type",
    [
        "Microstrip Patch — CST 2.4 GHz (FR-4)",
        "Dipole (Omnidirectional)",
        "Sector Antenna (High-Gain)",
    ],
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
# Link Budget Baseline (50 m) — Grounded in CST Realized Gain
# ---------------------------------------------------------
gain_map = {
    "Microstrip Patch — CST 2.4 GHz (FR-4)": CST_REALIZED_GAIN_DBI,
    "Dipole (Omnidirectional)": 2.15,
    "Sector Antenna (High-Gain)": 14.0,
}
base_gain_dbi = gain_map[antenna_type]

fspl_50m = 20 * np.log10(50) + 20 * np.log10(frequency_ghz * 1e9) - 147.55
# Light indoor/outdoor fading margin (~12 dB)
baseline_rssi = tx_power_dbm + base_gain_dbi - fspl_50m - 12.0
baseline_snr = max(16.0, baseline_rssi + 90.0)

tilt_loss_db = 0.0
if antenna_type == "Microstrip Patch — CST 2.4 GHz (FR-4)":
    tilt_loss_db = max(0.0, CST_DIRECTIVITY_DBI - float(cst_directivity_at_deg(tilt_angle)))
elif antenna_type == "Sector Antenna (High-Gain)":
    tilt_loss_db = min(22.0, (abs(tilt_angle) / 60.0) ** 1.4 * 22.0)

eff_sig_base = baseline_rssi - tilt_loss_db
eff_snr_base = baseline_snr - tilt_loss_db * 0.85

def pattern_dbi(angles_deg, ant_type, shift_deg=0.0):
    shifted = angles_deg - shift_deg
    if ant_type == "Microstrip Patch — CST 2.4 GHz (FR-4)":
        return cst_directivity_at_deg(shifted)
    elif ant_type == "Dipole (Omnidirectional)":
        return np.full_like(np.asarray(shifted, dtype=float), 2.15)
    else:
        pat = np.maximum(0.03, np.maximum(0.0, np.cos(np.deg2rad(shifted))) ** 4.5)
        return 14.0 + 10.0 * np.log10(pat)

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
    packet_loss[50:85] += rng.uniform(7, 15, 35)
elif scenario == "Auto-Mix Random Faults":
    signal[20:38] -= rng.uniform(16, 22, 18)
    snr[20:38] -= rng.uniform(12, 17, 18)
    packet_loss[20:38] += rng.uniform(5, 12, 18)
    snr[55:72] -= rng.uniform(13, 18, 17)
    packet_loss[55:72] += rng.uniform(5, 10, 17)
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

for col in ["Signal_Strength_dBm", "SNR_dB", "Packet_Loss_pct", "Latency_ms"]:
    rm = df[col].rolling(window=15, min_periods=5).mean()
    rs = df[col].rolling(window=15, min_periods=5).std().replace(0, np.nan)
    df[f"{col}_Z"] = ((df[col] - rm) / rs).fillna(0.0).abs()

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

res = df.apply(classify_row, axis=1)
df["Status"] = [r[0] for r in res]
df["Probable_Cause"] = [r[1] for r in res]
anomalies_df = df[df["Status"] == "Anomaly"].copy()

active_fault_ratio = len(anomalies_df) / len(df)
gain_penalty_db = min(10.0, active_fault_ratio * 12.0 + tilt_loss_db * 0.4)

# ---------------------------------------------------------
# Tabs
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Real-Time Telemetry",
        "Radiation Pattern (CST)",
        "Coverage Map",
        "Alerts & Export",
    ]
)

# ---------- TAB 1: SILKY-SMOOTH 60 FPS CANVAS ----------
with tab1:
    cfg = {
        "sigBase": float(eff_sig_base),
        "snrBase": float(eff_snr_base),
        "sigThresh": float(sig_thresh),
        "snrThresh": float(snr_thresh),
        "lossThresh": float(loss_thresh),
        "latThresh": float(lat_thresh),
        "scenario": scenario,
        "speed": int(scroll_speed),
    }

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; font-family: 'Inter', system-ui, -apple-system, sans-serif; }}
        body {{ margin: 0; padding: 2px; background: transparent; color: #e2e8f0; }}
        .banner {{
          padding: 9px 15px;
          border-radius: 10px;
          margin-bottom: 12px;
          font-size: 13px;
          font-weight: 600;
          letter-spacing: 0.2px;
          display: flex;
          justify-content: space-between;
          align-items: center;
          border: 1px solid rgba(34, 197, 94, 0.35);
          background: rgba(15, 23, 42, 0.85);
          color: #4ade80;
          box-shadow: 0 4px 16px rgba(0, 0, 0, 0.28);
        }}
        .banner.alert {{
          background: rgba(69, 10, 10, 0.72);
          color: #fca5a5;
          border-color: rgba(239, 68, 68, 0.55);
        }}
        .grid {{
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 12px;
        }}
        .card {{
          background: linear-gradient(180deg, rgba(15, 23, 42, 0.92), rgba(9, 14, 24, 0.96));
          border: 1px solid #1e293b;
          border-radius: 12px;
          padding: 10px 12px 6px 12px;
          box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
        }}
        .card-head {{
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          margin-bottom: 4px;
        }}
        .title {{
          font-size: 12px;
          text-transform: uppercase;
          letter-spacing: 0.6px;
          color: #94a3b8;
          font-weight: 600;
        }}
        .val {{
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
          font-size: 15px;
          font-weight: 700;
        }}
        canvas {{ width: 100%; height: 145px; display: block; }}
      </style>
    </head>
    <body>
      <div id="statusBanner" class="banner">
        <span id="statusText">● HEALTHY OPERATION</span>
        <span id="clockText" style="font-family:ui-monospace,monospace;font-size:12px;opacity:0.85;"></span>
      </div>

      <div class="grid">
        <div class="card">
          <div class="card-head">
            <span class="title">Signal Strength (dBm)</span>
            <span id="v_sig" class="val" style="color:#38bdf8;">--</span>
          </div>
          <canvas id="c_sig"></canvas>
        </div>
        <div class="card">
          <div class="card-head">
            <span class="title">SNR (dB)</span>
            <span id="v_snr" class="val" style="color:#34d399;">--</span>
          </div>
          <canvas id="c_snr"></canvas>
        </div>
        <div class="card">
          <div class="card-head">
            <span class="title">Packet Loss (%)</span>
            <span id="v_loss" class="val" style="color:#fb923c;">--</span>
          </div>
          <canvas id="c_loss"></canvas>
        </div>
        <div class="card">
          <div class="card-head">
            <span class="title">Latency (ms)</span>
            <span id="v_lat" class="val" style="color:#a78bfa;">--</span>
          </div>
          <canvas id="c_lat"></canvas>
        </div>
      </div>

      <script>
        const CFG = {json.dumps(cfg)};
        const BUFFER = 180;
        let t = 0;
        let activeFault = "none";
        let faultTimer = 0;

        const data = {{
          sig: Array(BUFFER).fill(CFG.sigBase),
          snr: Array(BUFFER).fill(CFG.snrBase),
          loss: Array(BUFFER).fill(0.9),
          lat: Array(BUFFER).fill(28.0)
        }};

        function nextState() {{
          t += 0.08;
          if (CFG.scenario === "Normal Operation") {{
            activeFault = "none";
          }} else if (CFG.scenario === "Antenna Misalignment / Coverage Drop") {{
            activeFault = "misalign";
          }} else if (CFG.scenario === "RF Interference") {{
            activeFault = "interf";
          }} else if (CFG.scenario === "Network Congestion") {{
            activeFault = "cong";
          }} else {{
            if (faultTimer <= 0) {{
              const r = Math.random();
              if (r < 0.14) {{ activeFault = "misalign"; faultTimer = 45; }}
              else if (r < 0.28) {{ activeFault = "interf"; faultTimer = 45; }}
              else if (r < 0.42) {{ activeFault = "cong"; faultTimer = 45; }}
              else {{ activeFault = "none"; faultTimer = 70; }}
            }} else {{
              faultTimer--;
            }}
          }}

          let sig = CFG.sigBase + Math.sin(t) * 1.4 + Math.cos(t * 2.3) * 0.6 + (Math.random() - 0.5) * 1.2;
          let snr = CFG.snrBase + Math.cos(t * 0.9) * 1.1 + (Math.random() - 0.5) * 0.9;
          let loss = 0.9 + Math.abs(Math.sin(t * 0.6)) * 0.5 + (Math.random() - 0.5) * 0.3;
          let lat = 28 + Math.sin(t * 1.1) * 4.5 + (Math.random() - 0.5) * 3.0;

          const targetSigDrop = activeFault === "misalign" ? 21 : 0;
          const targetSnrDrop = activeFault === "misalign" ? 16 : (activeFault === "interf" ? 15 : 0);
          const targetLossAdd = activeFault === "cong" ? 9.5 : (activeFault === "misalign" ? 7.5 : (activeFault === "interf" ? 6.5 : 0));
          const targetLatAdd  = activeFault === "cong" ? 85 : (activeFault === "misalign" ? 35 : (activeFault === "interf" ? 22 : 0));

          sig  = data.sig[BUFFER - 1]  * 0.72 + (sig - targetSigDrop)  * 0.28;
          snr  = data.snr[BUFFER - 1]  * 0.72 + (snr - targetSnrDrop)  * 0.28;
          loss = data.loss[BUFFER - 1] * 0.72 + (loss + targetLossAdd) * 0.28;
          lat  = data.lat[BUFFER - 1]  * 0.72 + (lat + targetLatAdd)   * 0.28;

          loss = Math.max(0.1, Math.min(30, loss));
          lat = Math.max(8, Math.min(180, lat));

          data.sig.push(sig);   data.sig.shift();
          data.snr.push(snr);   data.snr.shift();
          data.loss.push(loss); data.loss.shift();
          data.lat.push(lat);   data.lat.shift();

          const sigBad  = sig  < CFG.sigThresh;
          const snrBad  = snr  < CFG.snrThresh;
          const lossBad = loss > CFG.lossThresh;
          const latBad  = lat  > CFG.latThresh;

          let msg = "● HEALTHY OPERATION";
          let isAlert = false;
          if (sigBad && snrBad) {{
            msg = "▲ ALERT — Weak Signal / Antenna Misalignment"; isAlert = true;
          }} else if (!sigBad && snrBad) {{
            msg = "▲ ALERT — RF Interference Detected"; isAlert = true;
          }} else if (!sigBad && !snrBad && (lossBad || latBad)) {{
            msg = "▲ ALERT — Network Congestion (High Loss / Latency)"; isAlert = true;
          }} else if (sigBad || lossBad || latBad) {{
            msg = "▲ ALERT — Threshold Violation"; isAlert = true;
          }}

          const banner = document.getElementById("statusBanner");
          banner.className = isAlert ? "banner alert" : "banner";
          document.getElementById("statusText").textContent = msg;
          document.getElementById("clockText").textContent = new Date().toLocaleTimeString();

          document.getElementById("v_sig").textContent  = sig.toFixed(1) + " dBm";
          document.getElementById("v_snr").textContent  = snr.toFixed(1) + " dB";
          document.getElementById("v_loss").textContent = loss.toFixed(2) + " %";
          document.getElementById("v_lat").textContent  = lat.toFixed(1) + " ms";
        }}

        function drawPlot(canvasId, series, minY, maxY, color, glowRgba, thresh, isLowBad) {{
          const canvas = document.getElementById(canvasId);
          const dpr = window.devicePixelRatio || 1;
          const rect = canvas.getBoundingClientRect();
          if (canvas.width !== Math.floor(rect.width * dpr) || canvas.height !== Math.floor(rect.height * dpr)) {{
            canvas.width = Math.floor(rect.width * dpr);
            canvas.height = Math.floor(rect.height * dpr);
          }}
          const ctx = canvas.getContext("2d");
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          const W = rect.width;
          const H = rect.height;
          ctx.clearRect(0, 0, W, H);

          const padL = 38, padR = 8, padT = 8, padB = 10;
          const plotW = W - padL - padR;
          const plotH = H - padT - padB;
          const toY = (v) => padT + plotH * (1 - (v - minY) / (maxY - minY));

          ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
          ctx.lineWidth = 1;
          ctx.fillStyle = "#64748b";
          ctx.font = "10px ui-monospace, monospace";
          for (let i = 0; i <= 4; i++) {{
            const y = padT + (plotH * i) / 4;
            const val = maxY - ((maxY - minY) * i) / 4;
            ctx.beginPath();
            ctx.moveTo(padL, y);
            ctx.lineTo(W - padR, y);
            ctx.stroke();
            ctx.fillText(val.toFixed(0), 2, y + 3);
          }}

          const ty = Math.max(padT, Math.min(H - padB, toY(thresh)));
          ctx.save();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = "rgba(239, 68, 68, 0.85)";
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(padL, ty);
          ctx.lineTo(W - padR, ty);
          ctx.stroke();
          ctx.restore();

          const grad = ctx.createLinearGradient(0, padT, 0, H - padB);
          grad.addColorStop(0, glowRgba);
          grad.addColorStop(1, "rgba(0, 0, 0, 0)");

          ctx.beginPath();
          for (let i = 0; i < series.length; i++) {{
            const x = padL + (plotW * i) / (series.length - 1);
            const y = Math.max(padT, Math.min(H - padB, toY(series[i])));
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }}
          ctx.lineTo(W - padR, H - padB);
          ctx.lineTo(padL, H - padB);
          ctx.closePath();
          ctx.fillStyle = grad;
          ctx.fill();

          ctx.beginPath();
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.2;
          for (let i = 0; i < series.length; i++) {{
            const x = padL + (plotW * i) / (series.length - 1);
            const y = Math.max(padT, Math.min(H - padB, toY(series[i])));
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }}
          ctx.stroke();

          ctx.fillStyle = "#ef4444";
          for (let i = 0; i < series.length; i += 3) {{
            const v = series[i];
            const bad = isLowBad ? v < thresh : v > thresh;
            if (bad) {{
              const x = padL + (plotW * i) / (series.length - 1);
              const y = Math.max(padT, Math.min(H - padB, toY(v)));
              ctx.beginPath();
              ctx.arc(x, y, 2.8, 0, Math.PI * 2);
              ctx.fill();
            }}
          }}
        }}

        let frameCount = 0;
        const stepEvery = Math.max(1, 6 - CFG.speed);

        function loop() {{
          frameCount++;
          if (frameCount % stepEvery === 0) {{
            nextState();
          }}
          drawPlot("c_sig",  data.sig,  -105, -40, "#38bdf8", "rgba(56,189,248,0.18)", CFG.sigThresh,  true);
          drawPlot("c_snr",  data.snr,     0,  40, "#34d399", "rgba(52,211,153,0.18)", CFG.snrThresh,  true);
          drawPlot("c_loss", data.loss,    0,  22, "#fb923c", "rgba(251,146,60,0.18)", CFG.lossThresh, false);
          drawPlot("c_lat",  data.lat,     0, 170, "#a78bfa", "rgba(167,139,250,0.18)", CFG.latThresh, false);
          requestAnimationFrame(loop);
        }}
        loop();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=430, scrolling=False)

# ---------- TAB 2: REAL CST 2D & 3D RADIATION PATTERN ----------
with tab2:
    if antenna_type == "Microstrip Patch — CST 2.4 GHz (FR-4)":
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Peak Directivity", f"{CST_DIRECTIVITY_DBI:.3f} dBi")
        m2.metric("Realized Gain", f"{CST_REALIZED_GAIN_DBI:.2f} dBi")
        m3.metric("Rad. Efficiency", f"{CST_RAD_EFF_DB:.3f} dB", "48.1%")
        m4.metric("Total Efficiency", f"{CST_TOT_EFF_DB:.3f} dB", "36.6%")
        m5.metric("Best S1,1", "-14.9 dB", "at 2.33 GHz")

    col_2d, col_3d = st.columns(2)
    theta_deg = np.linspace(0, 360, 361)

    baseline_dbi = pattern_dbi(theta_deg, antenna_type, shift_deg=0.0)
    active_dbi = pattern_dbi(theta_deg, antenna_type, shift_deg=tilt_angle) - (gain_penalty_db * 0.5)

    with col_2d:
        fig_polar = go.Figure()
        fig_polar.add_trace(
            go.Scatterpolar(
                r=baseline_dbi,
                theta=theta_deg,
                mode="lines",
                name="CST Baseline (Phi=0.0°)" if "CST" in antenna_type else "Baseline",
                line=dict(color="#38bdf8", dash="dash", width=2),
            )
        )
        fig_polar.add_trace(
            go.Scatterpolar(
                r=active_dbi,
                theta=theta_deg,
                mode="lines",
                fill="toself",
                fillcolor="rgba(244, 63, 94, 0.22)",
                name="Active State",
                line=dict(color="#fb7185", width=2.5),
            )
        )
        fig_polar.update_layout(
            title=dict(
                text="2D Polar Directivity (dBi) — Phi = 0.0°",
                font=dict(color="#e2e8f0", size=14),
            ),
            paper_bgcolor="rgba(15, 23, 42, 0.82)",
            font=dict(color="#94a3b8"),
            polar=dict(
                bgcolor="rgba(9, 14, 24, 0.9)",
                radialaxis=dict(range=[-10, 15 if "Sector" in antenna_type else 8], gridcolor="#1e293b", linecolor="#334155"),
                angularaxis=dict(direction="clockwise", rotation=90, gridcolor="#1e293b", linecolor="#334155"),
            ),
            height=450,
            margin=dict(l=35, r=35, t=50, b=30),
        )
        st.plotly_chart(fig_polar, use_container_width=True)

    with col_3d:
        th_deg = np.linspace(0, 180, 55)
        ph_deg = np.linspace(0, 360, 55)
        TH_D, PH_D = np.meshgrid(th_deg, ph_deg)
        TH_R = np.deg2rad(TH_D)
        PH_R = np.deg2rad(PH_D)

        if antenna_type == "Dipole (Omnidirectional)":
            R_dbi = 2.15 + 10.0 * np.log10(np.maximum(0.05, np.sin(TH_R) ** 1.2))
            R_vis = np.maximum(0.05, np.sin(TH_R) ** 1.2)
        else:
            R_dbi = pattern_dbi(TH_D, antenna_type, shift_deg=tilt_angle)
            R_vis = np.maximum(0.08, (R_dbi + 10.0) / (24.0 if "Sector" in antenna_type else 16.5))

        R_vis = R_vis * max(0.45, 1.0 - gain_penalty_db / 22.0)

        X = R_vis * np.sin(TH_R) * np.cos(PH_R)
        Y = R_vis * np.sin(TH_R) * np.sin(PH_R)
        Z = R_vis * np.cos(TH_R)

        fig_3d = go.Figure(
            data=[
                go.Surface(
                    x=X, y=Y, z=Z,
                    surfacecolor=R_dbi,
                    colorscale="Turbo",
                    colorbar=dict(title="dBi", len=0.75),
                )
            ]
        )
        fig_3d.update_layout(
            title=dict(text="3D Directivity Lobe (CST Data)", font=dict(color="#e2e8f0", size=14)),
            paper_bgcolor="rgba(15, 23, 42, 0.82)",
            font=dict(color="#94a3b8"),
            scene=dict(
                xaxis=dict(backgroundcolor="#0b111d", gridcolor="#1e293b"),
                yaxis=dict(backgroundcolor="#0b111d", gridcolor="#1e293b"),
                zaxis=dict(backgroundcolor="#0b111d", gridcolor="#1e293b"),
            ),
            height=450,
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    st.info(
        f"Source: **CST Studio Suite 2025 (FR-4, {CST_MESH_CELLS:,} cells)**  |  "
        f"S1,1 @ 2.4 GHz: **-6.3 dB**  |  IEEE Gain: **{CST_IEEE_GAIN_DBI:.2f} dBi**  |  "
        f"Tilt Loss: **{tilt_loss_db:.2f} dB**"
    )

# ---------- TAB 3: 2D COVERAGE HEATMAP ----------
with tab3:
    grid = np.linspace(-50, 50, 71)
    XX, YY = np.meshgrid(grid, grid)
    dist = np.maximum(np.sqrt(XX**2 + YY**2), 2.0)
    angles_deg = np.rad2deg(np.arctan2(YY, XX))

    dir_dbi_grid = pattern_dbi(angles_deg, antenna_type, shift_deg=tilt_angle)
    eff_loss_db = CST_TOT_EFF_DB if "CST" in antenna_type else 0.0
    eff_gain = dir_dbi_grid + eff_loss_db - gain_penalty_db * 0.5
    path_loss_grid = 20 * np.log10(dist) + 20 * np.log10(frequency_ghz * 1e9) - 147.55
    rssi_grid = np.clip(tx_power_dbm + eff_gain - path_loss_grid - 12.0, -110, -30)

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
            x=[0], y=[0],
            mode="markers+text",
            text=["TX"],
            textposition="top center",
            textfont=dict(color="#f8fafc", size=12),
            marker=dict(color="#ef4444", size=12, symbol="x"),
            showlegend=False,
        )
    )
    fig_hm.update_layout(
        title=dict(text="Signal Coverage Map (100m × 100m)", font=dict(color="#e2e8f0", size=14)),
        paper_bgcolor="rgba(15, 23, 42, 0.82)",
        plot_bgcolor="#0b111d",
        font=dict(color="#94a3b8"),
        xaxis=dict(title="X Position (m)", gridcolor="#1e293b"),
        yaxis=dict(title="Y Position (m)", gridcolor="#1e293b"),
        height=520,
        margin=dict(l=30, r=20, t=48, b=30),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# ---------- TAB 4: ALERTS LOG & EXPORT ----------
with tab4:
    st.markdown(f"#### Detected Events: **{len(anomalies_df)}** / {len(df)}")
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
        st.success("No anomalies detected under current thresholds.")

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Dataset (CSV)",
        data=csv_data,
        file_name="wireless_network_antenna_dataset.csv",
        mime="text/csv",
    )
