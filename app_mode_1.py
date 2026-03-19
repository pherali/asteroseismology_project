import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from astropy.io import fits
from astropy.timeseries import LombScargle
from scipy.optimize import curve_fit
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, spearmanr 
import re

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Asteroseismic Activity Tracker",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- HELPER FUNCTIONS ---

def load_fits_data(uploaded_file):
    """
    Robust loader for both KASOC (Kepler) and TASOC (TESS) files.
    """
    try:
        with fits.open(uploaded_file) as hdul:
            if 'LIGHTCURVE' in hdul:
                data = hdul['LIGHTCURVE'].data
            elif 'MOM_RAW' in hdul: 
                data = hdul['MOM_RAW'].data
            else:
                data = hdul[1].data 

            cols = data.columns.names
            flux_col = None
            if 'FLUX_CORR' in cols: flux_col = 'FLUX_CORR' 
            elif 'PDCSAP_FLUX' in cols: flux_col = 'PDCSAP_FLUX' 
            elif 'SAP_FLUX' in cols: flux_col = 'SAP_FLUX'
            elif 'FLUX' in cols: flux_col = 'FLUX'
            
            if flux_col is None:
                return None, None, "No valid flux column found."

            time = data['TIME']
            flux = data[flux_col]
            
            mask = np.isfinite(time) & np.isfinite(flux)
            return time[mask].astype(float), flux[mask].astype(float), None

    except Exception as e:
        return None, None, str(e)

# --- MATH FUNCTIONS ---

def calculate_sph_series(time, flux, rot_period, window_mult=5, step_mult=1):
    if rot_period <= 0: return np.array([]), np.array([])

    window_size = window_mult * rot_period
    step_size = step_mult * rot_period
    
    t_start = time[0]
    t_end = time[-1]
    
    sph_values = []
    sph_times = []
    
    current_t = t_start
    while current_t + window_size < t_end:
        mask = (time >= current_t) & (time < current_t + window_size)
        f_seg = flux[mask]
        
        if len(f_seg) > 50: 
            mean_flux = np.mean(f_seg)
            std_flux = np.std(f_seg)
            
            if abs(mean_flux) > 1000:
                val = (std_flux / mean_flux) * 1e6
            else:
                val = std_flux
            
            sph_values.append(val)
            sph_times.append(current_t + (window_size / 2))
            
        current_t += step_size
        
    return np.array(sph_times), np.array(sph_values)

def gaussian_with_slope(x, height, center, width, bg_const, bg_slope):
    envelope = height * np.exp(-(x - center)**2 / (2 * width**2))
    background = bg_const + (bg_slope * (x - center))
    return envelope + background

def get_pmode_series(time, flux, numax, dnu, seg_days=100, step_days=50, progress_bar=None):
    t_start = time[0]
    t_end = time[-1]
    
    t_modes = []
    h_modes = []
    
    f_min_scan = numax - (8 * dnu)
    f_max_scan = numax + (8 * dnu)
    
    total_duration = t_end - t_start - seg_days
    if total_duration <= 0: return np.array([]), np.array([])
    total_steps = int(total_duration / step_days)
    current_step = 0
    
    current_t = t_start
    while current_t + seg_days < t_end:
        mask = (time >= current_t) & (time < current_t + seg_days)
        t_seg = time[mask]
        f_seg = flux[mask]
        
        if len(t_seg) > 500:
            flux_centered = f_seg - np.mean(f_seg)
            var = np.var(flux_centered)

            dt = np.median(np.diff(t_seg))
            nyquist = 0.5 * (1 / dt)
            min_freq = 1 / (t_seg[-1] - t_seg[0])

            ls_check = LombScargle(t_seg, flux_centered)
            f_c, p_c = ls_check.autopower(minimum_frequency=min_freq, maximum_frequency=nyquist, normalization='psd')
            correction = np.trapz(p_c, f_c) / var if var > 0 else 1.0

            ls = LombScargle(t_seg, f_seg)
            f, p = ls.autopower(
                minimum_frequency=f_min_scan / 11.574,
                maximum_frequency=f_max_scan / 11.574,
                normalization='psd',
                samples_per_peak=10
            )

            p_phys = p / correction
            p_smooth = gaussian_filter(p_phys, sigma=40)
            f_uHz = f * 11.574

            p0 = [np.max(p_smooth) - np.median(p_smooth), numax, 300, np.min(p_smooth), 0]
            bounds = (
                [0, numax - 200, 100, 0, -np.inf],
                [np.inf, numax + 200, 600, np.inf, np.inf]
            )

            try:
                popt, _ = curve_fit(gaussian_with_slope, f_uHz, p_smooth, p0=p0, bounds=bounds)
                width_fit = popt[2]
                height_fit = popt[0]
                
                # Basic sanity check on fit parameters
                if width_fit > 101 and width_fit < 599 and height_fit > 0.1:
                    t_modes.append(current_t + seg_days / 2)
                    h_modes.append(height_fit)
            except:
                pass
        
        current_t += step_days
        current_step += 1
        if progress_bar and total_steps > 0:
            progress = min(current_step / total_steps, 1.0)
            progress_bar.progress(progress, text=f"Fitting P-modes: Step {current_step}/{total_steps}")
            
    return np.array(t_modes), np.array(h_modes)

# --- ARTIFACT FILTERING ---

def filter_artifacts(t, h, window_size=5, tolerance=0.7):
    """
    Identifies 'bad' segments where the Mode Amplitude drops significantly 
    below the local rolling median (likely an artifact/dropout).
    
    Tolerance increased to 0.7: If a point is < 70% of its neighbors, it goes.
    """
    if len(h) < window_size:
        return t, h, 0, []

    df = pd.DataFrame({'t': t, 'h': h})
    
    # Calculate Rolling Median (centered)
    df['roll_med'] = df['h'].rolling(window=window_size, center=True, min_periods=1).median()
    
    mask_good = (df['h'] > 0.1) & (df['h'] > tolerance * df['roll_med'])
    
    removed_t = df.loc[~mask_good, 't'].values
    n_removed = len(removed_t)
    
    return t[mask_good], h[mask_good], n_removed, removed_t

# --- MAIN APP ---

def main():
    st.title("✨ Asteroseismic Activity Tracker")
    st.markdown("Analyse KASOC (Kepler) and TASOC (TESS) data files.")

    # --- SIDEBAR ---
    with st.sidebar:
        st.header("1. Upload Data")
        uploaded_files = st.file_uploader("Upload .fits files", type=["fits"], accept_multiple_files=True)
        
        selected_file = None
        t_all, f_all = None, None
        
        numax_val, dnu_val, rot_val = 3090.0, 135.0, 25.0
        kic_str = "Unknown"
        found_config = False
        opt_window = 100
        opt_step = 50
        
        if uploaded_files:
            file_dict = {f.name: f for f in uploaded_files}
            selected_file_name = st.selectbox("Select a file to analyze:", list(file_dict.keys()))
            selected_file = file_dict[selected_file_name]
            
            t_all, f_all, err_msg = load_fits_data(selected_file)
            
            if t_all is not None:
                try:
                    df_config = pd.read_csv("/Users/Abhay/Desktop/Project/Term 2/Programs/Week 5+/mode_1.csv")
                    df_config.columns = df_config.columns.str.strip()
                    df_config['KIC'] = df_config['KIC'].astype(str)
                    match = re.search(r'\d+', selected_file_name)
                    if match:
                        kic_str = str(int(match.group()))
                        row = df_config[df_config['KIC'] == kic_str]
                        if not row.empty:
                            numax_val = float(row.iloc[0]['numax'])
                            dnu_val = float(row.iloc[0]['deltanu'])
                            rot_val = float(row.iloc[0]['Prot'])
                            found_config = True
                            opt_window = max(50, int(4 * rot_val))
                            opt_step = max(5, int(opt_window * 0.2))
                except:
                    pass
            else:
                st.error(f"Error loading file: {err_msg}")

        st.divider()
        st.header("2. Star Parameters")
        
        if found_config:
            st.success(f"✅ Auto-loaded parameters for ID {kic_str}")
        elif selected_file:
            st.warning("⚠️ Star not found in config. Using defaults.")

        col1, col2 = st.columns(2)
        with col1:
            numax_in = st.number_input("NuMax (uHz)", value=numax_val)
            dnu_in = st.number_input("DeltaNu (uHz)", value=dnu_val)
        with col2:
            rot_in = st.number_input("Rot. Period (Days)", value=rot_val)

        st.divider()
        st.header("3. Analysis Settings")
        sph_mult = st.number_input("Sph Window (x Rot)", value=5, min_value=1)
        mode_win = st.slider("Mode Window (Days)", 20, 300, opt_window)
        mode_step = st.slider("Mode Step (Days)", 5, 100, opt_step)
        
        st.divider()
        st.header("4. Visual Smoothing")
        smooth_sigma = st.slider("Correlation Smoothing (Days)", 10, 100, 40, 
                                 help="Increase this to ignore small jitter and correlate the long-term cycle trend.")

        run_btn = st.button("Generate Activity Plot", type="primary")

    # --- MAIN AREA ---
    if selected_file and t_all is not None:
        
        # --- SPECTRUM INSPECTOR ---
        with st.expander("🔎 Spectrum Inspector (Verify P-modes)", expanded=True):
            st.markdown("Check if an oscillation envelope is visible at the expected **NuMax**.")
            if st.button("Calculate Global Power Spectrum"):
                with st.spinner("Calculating PSD..."):
                    f_centered = (f_all - np.mean(f_all)) * np.hanning(len(f_all))
                    ls = LombScargle(t_all, f_centered)
                    max_f = (numax_in + 2000) / 11.574
                    freq, power = ls.autopower(maximum_frequency=max_f, normalization='psd')
                    freq_uHz = freq * 11.574
                    power_smooth = gaussian_filter(power, sigma=20)
                    
                    fig_spec = go.Figure()
                    fig_spec.add_trace(go.Scatter(x=freq_uHz, y=power, mode='lines', line=dict(color='gray', width=0.5), opacity=0.5, name='Raw PSD'))
                    fig_spec.add_trace(go.Scatter(x=freq_uHz, y=power_smooth, mode='lines', line=dict(color='#4ecdc4', width=2), name='Smoothed PSD'))
                    fig_spec.add_vline(x=numax_in, line_dash="dash", line_color="red", annotation_text="Expected NuMax")
                    fig_spec.update_layout(title="Global Power Spectrum Density", xaxis_title="Frequency (uHz)", yaxis_title="Power Spectral Density", template="plotly_dark", height=400, xaxis=dict(range=[max(0, numax_in - 1000), numax_in + 1000]))
                    st.plotly_chart(fig_spec, use_container_width=True)

        # --- FULL ANALYSIS ---
        if run_btn:
            st.divider()
            st.subheader(f"Cycle Analysis: {selected_file.name}")
            
            t_start_val = t_all[0]
            duration = t_all[-1] - t_all[0]
            
            if duration < mode_win:
                st.error(f"⚠️ Dataset duration ({duration:.1f} days) is shorter than Mode Window.")
            else:
                progress_bar = st.progress(0, text="Starting analysis...")
                
                # 1. Calculate Sph
                t_sph, s_sph = calculate_sph_series(t_all, f_all, rot_in, sph_mult, step_mult=1)
                
                # 2. Calculate P-modes
                t_mode_raw, h_mode_raw = get_pmode_series(t_all, f_all, numax_in, dnu_in, mode_win, mode_step, progress_bar)
                
                # 3. Filter Artifacts (Tighter tolerance)
                t_mode, h_mode, n_removed, t_removed = filter_artifacts(t_mode_raw, h_mode_raw)

                progress_bar.empty()
                
                if n_removed > 0:
                    st.info(f"🛡️ **Artifact Cleaning:** Removed {n_removed} suspicious segments.")
                
                if len(t_sph) > 0 and len(t_mode) > 0:
                    df_sph = pd.DataFrame({'Time': t_sph - t_start_val, 'Sph': s_sph})
                    df_mode = pd.DataFrame({'Time': t_mode - t_start_val, 'Height': h_mode})
                    
                    # Basic Smooth for Plotting
                    df_sph['Smooth'] = df_sph['Sph'].rolling(window=3, center=True, min_periods=1).mean()
                    df_mode['Smooth'] = df_mode['Height'].rolling(window=3, center=True, min_periods=1).mean()

                    # --- CORRELATION OPTIMIZATION ---
                    # 1. Interpolate to common grid (10-day steps)
                    t_min = max(df_sph['Time'].min(), df_mode['Time'].min())
                    t_max = min(df_sph['Time'].max(), df_mode['Time'].max())
                    common_time = np.arange(t_min, t_max, 10.0)

                    sph_interp = np.interp(common_time, df_sph['Time'], df_sph['Smooth'])
                    mode_interp = np.interp(common_time, df_mode['Time'], df_mode['Smooth'])
                    
                    # 2. APPLY HEAVY SMOOTHING FOR CORRELATION
                    # This forces the math to ignore "jitter" and see the "Cycle".
                    # Convert 'Days' slider to 'Grid Points' (Grid is 10 days)
                    sigma_grid = smooth_sigma / 10.0 
                    
                    sph_trend = gaussian_filter(sph_interp, sigma=sigma_grid)
                    mode_trend = gaussian_filter(mode_interp, sigma=sigma_grid)

                    valid_mask = np.isfinite(sph_trend) & np.isfinite(mode_trend)
                    
                    if np.sum(valid_mask) > 5:
                        r_p, p_p = pearsonr(sph_trend[valid_mask], mode_trend[valid_mask])
                        r_s, p_s = spearmanr(sph_trend[valid_mask], mode_trend[valid_mask])

                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Pearson r (Trend)", f"{r_p:.3f}")
                        c2.metric("Significance p",  f"{p_p:.3e}")
                        c3.metric("Spearman ρ",     f"{r_s:.3f}")
                        c4.metric("Significance p", f"{p_s:.3e}")
                        
                        if r_p < -0.5:
                            st.success(f"✅ **Strong Anti-Correlation (r={r_p:.2f})**. Physics confirmed.")
                        elif r_p < -0.2:
                            st.success(f"✅ **Moderate Anti-Correlation (r={r_p:.2f})**.")
                        elif r_p > 0.2:
                            st.warning(f"⚠️ Positive Correlation (r={r_p:.2f}). Check for leakage.")
                        else:
                            st.info(f"ℹ️ Weak Correlation (r={r_p:.2f}). Try increasing Smoothing.")
                    
                    # Plot
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    
                    fig.add_trace(go.Scatter(x=df_sph['Time'], y=df_sph['Smooth'], name="Sph (Activity)",
                                   line=dict(color='#ff6b6b', width=3), mode='lines+markers'), secondary_y=False)
                    
                    fig.add_trace(go.Scatter(x=df_mode['Time'], y=df_mode['Smooth'], name="P-mode Amplitude",
                                   line=dict(color='#4ecdc4', width=3, dash='solid'), mode='lines+markers'), secondary_y=True)

                    # Optional: Show the trend line used for math
                    # fig.add_trace(go.Scatter(x=common_time, y=mode_trend, name="Trend (Math)", line=dict(color='yellow', width=1, dash='dot')), secondary_y=True)

                    fig.update_layout(title=f"Activity Cycle: {selected_file.name}", xaxis_title="Time (days)", template="plotly_dark", hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                    fig.update_yaxes(title_text="Magnetic Activity Sph (ppm)", secondary_y=False, color='#ff6b6b')
                    fig.update_yaxes(title_text="Mode Amplitude (ppm^2/uHz)", secondary_y=True, color='#4ecdc4')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    col_d1, col_d2 = st.columns(2)
                    with col_d1: st.download_button("Download Sph Data", df_sph.to_csv(index=False).encode('utf-8'), "sph_data.csv")
                    with col_d2: st.download_button("Download P-mode Data", df_mode.to_csv(index=False).encode('utf-8'), "pmode_data.csv")
                else:
                    st.error("Analysis failed. No valid segments found.")

    elif not selected_file:
        st.info("👈 Please upload a FITS file to begin.")

if __name__ == "__main__":
    main()