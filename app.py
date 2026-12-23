import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="SlurryFlow Pro | Mining Pipeline & Pump Sizing",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ SlurryFlow Pro: Industrial Slurry Pipeline & Pump Simulator")
st.markdown(
    "**Hydraulic Audit, Deposition Velocity Check, HGL Profile & Pipe Sizing Tool for Mining Tailings & Concentrates**"
)
st.divider()

# ==============================================================================
# SIDEBAR: ENGINEERING INPUTS
# ==============================================================================
st.sidebar.header("1. Slurry Rheology & Solid Properties")
flow_regime_model = st.sidebar.selectbox(
    "Flow Regime Model",
    [
        "Homogeneous / Fine Tailings (Bingham Plastic)",
        "Heterogeneous / Coarse Slurry (Durand-Condolios)"
    ]
)

Ss = st.sidebar.number_input("Solids Specific Gravity (Ss)", min_value=1.2, max_value=7.5, value=2.90, step=0.05)
Cw_pct = st.sidebar.slider("Solids Concentration by Weight, Cw (%)", min_value=5, max_value=65, value=38, step=1)
Cw = Cw_pct / 100.0

if "Bingham" in flow_regime_model:
    tau_y = st.sidebar.number_input("Yield Stress, τy (Pa)", min_value=0.1, max_value=100.0, value=6.5, step=0.5)
    eta_p = st.sidebar.number_input("Plastic Viscosity, ηp (Pa·s)", min_value=0.001, max_value=0.500, value=0.022, step=0.002, format="%.3f")
    d50_um = 45.0
else:
    d50_um = st.sidebar.number_input("Median Particle Size, d50 (microns)", min_value=50.0, max_value=2000.0, value=250.0, step=25.0)
    tau_y, eta_p = 0.0, 0.001

st.sidebar.header("2. Pipeline & Pump Parameters")
pipe_nominal = st.sidebar.selectbox(
    "Selected Pipe Size (HDPE SDR 11)",
    options=[
        ('8" (ID: 0.180 m)', 0.180),
        ('10" (ID: 0.226 m)', 0.226),
        ('12" (ID: 0.272 m)', 0.272),
        ('14" (ID: 0.320 m)', 0.320),
        ('16" (ID: 0.364 m)', 0.364),
        ('18" (ID: 0.410 m)', 0.410),
    ],
    index=3,
    format_func=lambda x: x[0]
)
D = pipe_nominal[1]
eps_mm = st.sidebar.number_input("Pipe Roughness, ε (mm)", min_value=0.001, max_value=1.0, value=0.015, step=0.005, format="%.3f")
eps = eps_mm / 1000.0
K_minor = st.sidebar.number_input("Minor Loss Coefficient (ΣK fittings)", min_value=0.0, max_value=100.0, value=15.0, step=1.0)
PN_rating = st.sidebar.number_input("Max Allowable Pipe Pressure (bar)", min_value=4.0, max_value=40.0, value=16.0, step=1.0)

st.sidebar.header("3. Operating Duty Point")
Q_target = st.sidebar.number_input("Design Flowrate, Q (m³/h)", min_value=20.0, max_value=2500.0, value=420.0, step=10.0)
pump_eff = st.sidebar.slider("Pump Efficiency (%)", min_value=40, max_value=85, value=65, step=1) / 100.0

# ==============================================================================
# PIPELINE ELEVATION PROFILE EDITOR
# ==============================================================================
with st.expander("📍 Pipeline Route & Elevation Profile (Click to Edit Terrain Contours)", expanded=False):
    st.caption("Define distance vs. elevation along the pipeline route to detect high-point vacuum / slack flow risks.")
    default_profile = pd.DataFrame({
        "Distance (m)": [0.0, 700.0, 1400.0, 2100.0, 2800.0, 3500.0],
        "Elevation (m)": [100.0, 118.0, 112.0, 134.0, 130.0, 145.0]
    })
    profile_df = st.data_editor(default_profile, num_rows="dynamic", use_container_width=True)

profile_df = profile_df.dropna().sort_values("Distance (m)")
L_total = float(profile_df["Distance (m)"].iloc[-1] - profile_df["Distance (m)"].iloc[0])
Z_start = float(profile_df["Elevation (m)"].iloc[0])
Z_end = float(profile_df["Elevation (m)"].iloc[-1])
dZ = Z_end - Z_start
# ==============================================================================
# HYDRAULIC CALCULATION ENGINE
# ==============================================================================
g = 9.81
rho_w = 1000.0
mu_w = 0.001

def calc_slurry_props(Cw_val, Ss_val):
    Cv = (Cw_val / Ss_val) / ((Cw_val / Ss_val) + (1.0 - Cw_val))
    rho_m = rho_w * (1.0 + Cv * (Ss_val - 1.0))
    return Cv, rho_m

def calc_hydraulics(Q_m3h, D_val, Cv, rho_m):
    Q_m3s = Q_m3h / 3600.0
    A = 0.25 * np.pi * (D_val ** 2)
    V = Q_m3s / A

    if "Bingham" in flow_regime_model:
        He = (rho_m * tau_y * (D_val ** 2)) / (eta_p ** 2)
        Re_c = 2100.0 * (1.0 + (He / 3600.0) ** 0.35)
        V_crit = (Re_c * eta_p) / (rho_m * D_val)

        Re_B = max((rho_m * V * D_val) / eta_p, 1e-3)
        f_lam = (64.0 / Re_B) * (1.0 + (He / (6.0 * Re_B)))
        f_newton = 0.25 / (np.log10((eps / (3.7 * D_val)) + (5.74 / (Re_B ** 0.9))) ** 2)
        a_darby = -1.47 * (1.0 + 0.146 * np.exp(-2.9e-5 * He))
        f_turb = max((10.0 ** a_darby) * (Re_B ** -0.193), f_newton)

        if V < V_crit:
            f_eff = f_lam
            regime_status = "Laminar (Settling Risk)"
        else:
            f_eff = f_turb
            regime_status = "Turbulent (Safe)"

        hf_mayor = f_eff * (L_total / D_val) * ((V ** 2) / (2.0 * g))
    else:
        d_m = d50_um * 1e-6
        w_s = np.sqrt((4.0 / 3.0) * g * d_m * (Ss - 1.0))
        Cd_part = (4.0 * g * d_m * (Ss - 1.0)) / (3.0 * (w_s ** 2))

        FL = 1.15 * (Cv ** 0.15) if Cv > 0 else 1.0
        V_crit = FL * np.sqrt(2.0 * g * D_val * (Ss - 1.0))

        Re_w = max((rho_w * V * D_val) / mu_w, 1e-3)
        fw = 0.25 / (np.log10((eps / (3.7 * D_val)) + (5.74 / (Re_w ** 0.9))) ** 2)
        Jw = fw * (1.0 / D_val) * ((V ** 2) / (2.0 * g))

        psi = ((V ** 2) * np.sqrt(Cd_part)) / (g * D_val * (Ss - 1.0))
        phi = 82.0 * (max(psi, 0.05) ** -1.5)
        Jm = Jw * (1.0 + phi * Cv)
        hf_mayor = Jm * L_total

        regime_status = "Suspended (Safe)" if V >= V_crit else "Bed Load / Plugging Risk"

    hf_minor = K_minor * ((V ** 2) / (2.0 * g))
    hf_total = hf_mayor + hf_minor
    TDH = dZ + hf_total
    P_bar = (TDH * rho_m * g) / 1e5
    Power_kW = (Q_m3s * rho_m * g * TDH) / (1000.0 * pump_eff)

    return V, V_crit, TDH, hf_total, P_bar, Power_kW, regime_status

Cv, rho_m = calc_slurry_props(Cw, Ss)
V_op, V_crit, TDH_op, hf_op, P_op, Power_op, status_op = calc_hydraulics(Q_target, D, Cv, rho_m)

# ==============================================================================
# KPI SUMMARY CARDS & DIAGNOSTIC BANNER
# ==============================================================================
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Slurry Density", f"{rho_m:.0f} kg/m³", f"Cv: {Cv*100:.1f}%")
col2.metric("Flow Velocity", f"{V_op:.2f} m/s", f"Min Safe: {V_crit:.2f} m/s",
            delta_color="normal" if V_op >= V_crit else "inverse")
col3.metric("Total Dynamic Head", f"{TDH_op:.1f} m", f"Friction: {hf_op:.1f} m")
col4.metric("Discharge Pressure", f"{P_op:.2f} bar", f"Limit: {PN_rating:.0f} bar",
            delta_color="normal" if P_op <= PN_rating else "inverse")
col5.metric("Shaft Power Req.", f"{Power_op:.1f} kW", f"Eff: {pump_eff*100:.0f}%")

if V_op < V_crit:
    st.error(f"⚠️ **PLUGGING / SETTLING WARNING:** Operating velocity ({V_op:.2f} m/s) is below the critical threshold ({V_crit:.2f} m/s). Increase flowrate or select a smaller pipe diameter.")
elif P_op > PN_rating:
    st.error(f"⚠️ **OVER-PRESSURE WARNING:** Discharge pressure ({P_op:.2f} bar) exceeds pipe rating ({PN_rating:.0f} bar). Upgrade pipe PN class or increase diameter.")
elif V_op > 4.2:
    st.warning(f"⚠️ **HIGH ABRASION WARNING:** Velocity ({V_op:.2f} m/s) exceeds 4.2 m/s, accelerating pipe liner wear.")
else:
    st.success(f"✅ **SAFE OPERATING WINDOW:** Flow regime is **{status_op}** and discharge pressure is within pipe limits.")
# ==============================================================================
# TABS: VISUALIZATION, PIPE SIZING MATRIX & EXPORT
# ==============================================================================
tab1, tab2, tab3 = st.tabs(["📊 System Curve & HGL Profile", "📏 Multi-Pipe Sizing Matrix", "📥 Export Engineering Report"])

with tab1:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Plot 1: System Curve ---
    Q_range = np.linspace(max(20, Q_target * 0.2), Q_target * 1.6, 80)
    P_curve = [calc_hydraulics(q, D, Cv, rho_m)[4] for q in Q_range]
    Q_crit = V_crit * (0.25 * np.pi * D**2) * 3600.0

    ax1.plot(Q_range, P_curve, color="#1f77b4", linewidth=2.5, label=f"System Curve ({Cw_pct}% Solids)")
    ax1.axvline(Q_crit, color="#ff7f0e", linestyle="--", linewidth=1.8, label=f"Min Safe Flow: {Q_crit:.0f} m³/h")
    ax1.axhline(PN_rating, color="#d62728", linestyle="-.", linewidth=1.8, label=f"Max Pipe Rating: {PN_rating:.0f} bar")
    ax1.scatter([Q_target], [P_op], color="#2ca02c", s=110, zorder=5, edgecolors="black", label=f"Duty Point ({Q_target:.0f} m³/h, {P_op:.2f} bar)")

    ax1.set_title("1. System Pressure Curve & Safe Operating Window", fontweight="bold")
    ax1.set_xlabel("Flowrate, Q (m³/h)")
    ax1.set_ylabel("Pump Discharge Pressure (bar)")
    ax1.legend(loc="upper left", fontsize=8.5)

    # --- Plot 2: Hydraulic Grade Line (HGL) ---
    dist_arr = profile_df["Distance (m)"].values
    elev_arr = profile_df["Elevation (m)"].values
    HGL_start = Z_start + TDH_op
    HGL_arr = HGL_start - (hf_op * ((dist_arr - dist_arr[0]) / L_total))

    ax2.fill_between(dist_arr / 1000.0, min(elev_arr) - 15, elev_arr, color="#8c564b", alpha=0.3, label="Terrain Elevation (m)")
    ax2.plot(dist_arr / 1000.0, elev_arr, color="#8c564b", linewidth=2)
    ax2.plot(dist_arr / 1000.0, HGL_arr, color="#1f77b4", linewidth=2.5, marker="o", label="Hydraulic Grade Line (HGL)")

    min_margin = np.min(HGL_arr - elev_arr)
    if min_margin < 2.0:
        ax2.annotate(
            "⚠️ Low Pressure / Vacuum Risk at Peak!",
            xy=(dist_arr[np.argmin(HGL_arr - elev_arr)] / 1000.0, np.min(HGL_arr)),
            xytext=(0.2, 0.2), textcoords="axes fraction", color="red", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="red")
        )

    ax2.set_title("2. Hydraulic Grade Line (HGL) vs. Terrain Profile", fontweight="bold")
    ax2.set_xlabel("Pipeline Distance (km)")
    ax2.set_ylabel("Elevation / Head (m)")
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    st.subheader(f"Pipe Diameter Trade-Off Analysis at Q = {Q_target:.0f} m³/h")
    pipe_candidates = [
        ('8" SDR 11', 0.180),
        ('10" SDR 11', 0.226),
        ('12" SDR 11', 0.272),
        ('14" SDR 11', 0.320),
        ('16" SDR 11', 0.364),
        ('18" SDR 11', 0.410),
    ]
    matrix_rows = []
    for p_name, d_cand in pipe_candidates:
        v_c, vc_c, tdh_c, hf_c, p_c, pw_c, st_c = calc_hydraulics(Q_target, d_cand, Cv, rho_m)
        overall_ok = "✅ RECOMMENDED" if (v_c >= vc_c and v_c <= 4.2 and p_c <= PN_rating) else "❌ CHECK LIMITS"
        matrix_rows.append({
            "Pipe Size": p_name,
            "ID (m)": d_cand,
            "Velocity (m/s)": round(v_c, 2),
            "Min Safe Vel (m/s)": round(vc_c, 2),
            "TDH (m)": round(tdh_c, 1),
            "Pressure (bar)": round(p_c, 2),
            "Pump Power (kW)": round(pw_c, 1),
            "Flow Status": st_c,
            "Engineering Verdict": overall_ok
        })
    df_matrix = pd.DataFrame(matrix_rows)
    st.dataframe(df_matrix, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Download Simulation Data & Chart")
    csv_data = df_matrix.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📄 Download Pipe Sizing Matrix (CSV)",
        data=csv_data,
        file_name=f"SlurryFlow_Audit_Q{int(Q_target)}_Cw{Cw_pct}.csv",
        mime="text/csv"
    )

    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png", dpi=300)
    st.download_button(
        label="🖼️ Download High-Res Hydraulic Charts (PNG)",
        data=img_buf.getvalue(),
        file_name=f"SlurryFlow_Charts_Q{int(Q_target)}.png",
        mime="image/png"
    )
