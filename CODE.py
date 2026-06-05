import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from io import BytesIO

# ============================================
# CONFIGURATION
# ============================================
st.set_page_config(page_title="Groot Model - Gas Production", layout="wide")

st.title("🌱 Groot Model - Gas Production Analysis")
st.markdown("### Paste your PG data (0h will be automatically removed)")

# ============================================
# MATHEMATICAL FUNCTIONS
# ============================================

def groot_model(t, A, B, C):
    """Groot model equation (1996)"""
    return A / (1 + (B / t) ** C)

def fit_groot(temps, pg):
    """Fit Groot model to data (Solver equivalent)"""
    # Remove 0h automatically
    mask = temps > 0.1
    t = np.array(temps[mask])
    y = np.array(pg[mask])
    
    if len(t) < 4:
        return [np.nan, np.nan, np.nan]
    
    # Initial guesses (like Excel Solver start values)
    p0 = [max(y) * 1.2, np.median(t) * 0.8, 2.0]
    
    # Bounds to keep values positive (like Excel constraints)
    bounds = ([0, 0, 0.1], [np.inf, np.inf, 10])
    
    try:
        popt, _ = curve_fit(groot_model, t, y, p0=p0, maxfev=5000, bounds=bounds)
        return popt
    except:
        return [np.nan, np.nan, np.nan]

def calculate_tmax(B, C):
    """Time to reach maximum gas production rate"""
    return B * ((C - 1) / (C + 1)) ** (1 / C) if C > 1 else np.nan

def calculate_rmax(A, B, C, Tmax):
    """Maximum gas production rate"""
    if np.isnan(Tmax):
        return np.nan
    return A * (B ** C) * C * (Tmax ** (C - 1)) / ((1 + (B ** C) * (Tmax ** (-C))) ** 2)

def calculate_r2(y_true, y_pred):
    """Coefficient of determination"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

# ============================================
# DATA INPUT
# ============================================

st.subheader("1. Enter your PG data (ml/g MS)")

col1, col2 = st.columns(2)

with col1:
    st.write("**Times (h)** - one per line (0h will be removed)")
    times_input = st.text_area("Times", "0\n2\n4\n6\n8\n10\n12\n24\n48\n72", height=150)

with col2:
    st.write("**PG recorded (ml/g MS)** - one per line")
    pg_input = st.text_area("PG recorded", "0\n8.3\n17.6\n27.8\n38.1\n45.2\n56.5\n84.7\n98.1\n102.6", height=150)

# ============================================
# PROCESS BUTTON
# ============================================

if st.button("🚀 Run Groot Model", type="primary"):
    
    # Parse data
    try:
        times = np.array([float(x.strip()) for x in times_input.strip().split('\n') if x.strip()])
        pg_recorded = np.array([float(x.strip()) for x in pg_input.strip().split('\n') if x.strip()])
        
        if len(times) != len(pg_recorded):
            st.error("❌ Number of time points and PG values must match.")
            st.stop()
        
        # Remove 0h from data automatically
        mask = times > 0.1
        times_filtered = times[mask]
        pg_filtered = pg_recorded[mask]
        
        if len(times_filtered) < 4:
            st.error("❌ Need at least 4 data points after removing 0h.")
            st.stop()
        
        st.success(f"✅ Data loaded: {len(times)} points (removed 0h, {len(times_filtered)} points used for fitting)")
        
    except Exception as e:
        st.error(f"❌ Error parsing data: {e}")
        st.stop()
    
    # Fit Groot model (Solver equivalent)
    with st.spinner("Fitting Groot model..."):
        params = fit_groot(times_filtered, pg_filtered)
    
    if np.isnan(params[0]):
        st.error("❌ Groot model fitting failed. Check your data.")
        st.stop()
    
    A, B, C = params
    
    # Calculate all parameters
    Tmax = calculate_tmax(B, C)
    Rmax = calculate_rmax(A, B, C, Tmax)
    
    y_pred = groot_model(times_filtered, A, B, C)
    r2 = calculate_r2(pg_filtered, y_pred)
    
    # PG at 24h (interpolated from original data)
    pg_24h = np.interp(24, times, pg_recorded)
    
    # ============================================
    # DISPLAY RESULTS
    # ============================================
    
    st.subheader("2. Results")
    
    # Results table
    results = {
        "Parameter": ["A (ml/g MS)", "B (h)", "C", "Tmax (h)", "Rmax (ml/h)", "R²", "PG_24h (ml/g MS)"],
        "Value": [A, B, C, Tmax, Rmax, r2, pg_24h]
    }
    df_results = pd.DataFrame(results)
    st.dataframe(df_results, use_container_width=True)
    
    # ============================================
    # PLOT - Recorded vs Fitted
    # ============================================
    
    st.subheader("3. Graph - Recorded vs Fitted")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Recorded data (all points including 0h)
    ax.plot(times, pg_recorded, 'o', color='#2F5597', markersize=8, label='Recorded')
    
    # Fitted curve (only for t > 0)
    t_fit = np.linspace(0.1, max(times), 200)
    pg_fit = groot_model(t_fit, A, B, C)
    ax.plot(t_fit, pg_fit, '-', color='#C0504D', linewidth=2.5, label=f'Fitted (R²={r2:.3f})')
    
    ax.set_xlabel('Time (h)')
    ax.set_ylabel('PG (ml/g MS)')
    ax.set_title('Gas Production - Groot Model (0h removed from fitting)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    st.pyplot(fig)
    
    # ============================================
    # EXPORT RESULTS
    # ============================================
    
    st.subheader("4. Export Results")
    
    # Export table
    csv = df_results.to_csv(index=False)
    st.download_button(
        label="📥 Download results (CSV)",
        data=csv,
        file_name="groot_results.csv",
        mime="text/csv"
    )
    
    # Export plot
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    buf.seek(0)
    st.download_button(
        label="📥 Download graph (PNG)",
        data=buf,
        file_name="groot_graph.png",
        mime="image/png"
    )