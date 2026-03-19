import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from astropy.io import fits
from astropy.timeseries import LombScargle
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, spearmanr  
import re
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Magnetic Extinction (Scientific)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- SESSION STATE ---
if 'population_db' not in st.session_state:
    st.session_state['population_db'] = pd.DataFrame(
        columns=['Star_Name', 'KIC', 'log_RHK', 'SNR', 'Detected']
    )

if 'show_slope' not in st.session_state:
    st.session_state['show_slope'] = False

# New state variable for the SNR line
if 'show_snr_line' not in st.session_state:
    st.session_state['show_snr_line'] = False

# --- MATH FUNCTIONS ---

def calculate_masked_snr(time, flux, numax, dnu, snr_threshold=2.0):
    try:
        mask = np.isfinite(time) & np.isfinite(flux)
        t, f = time[mask], flux[mask]
        
        if len(t) < 500: return 0.0, False, None

        f = (f - np.mean(f)) * np.hanning(len(f))
        
        ls = LombScargle(t, f)
        max_f = (numax + 3000) / 11.574
        freq, power = ls.autopower(
            minimum_frequency=1.0/11.574, 
            maximum_frequency=max_f,
            normalization='psd',
            samples_per_peak=10
        )
        freq_uHz = freq * 11.574
        
        mask_signal_region = (freq_uHz > numax - 4*dnu) & (freq_uHz < numax + 4*dnu)
        mask_noise_wings = ~mask_signal_region 
        
        if np.sum(mask_noise_wings) < 10:
            bg_level = np.nanmedian(power)
            bg_model = np.ones_like(power) * bg_level
        else:
            noise_freqs = freq_uHz[mask_noise_wings]
            noise_powers = power[mask_noise_wings]
            
            bin_size = 50 
            bins = np.arange(noise_freqs[0], noise_freqs[-1], bin_size)
            
            bin_centers = []
            bin_medians = []
            
            for i in range(len(bins)-1):
                b_mask = (noise_freqs >= bins[i]) & (noise_freqs < bins[i+1])
                if np.sum(b_mask) > 0:
                    bin_centers.append(0.5*(bins[i]+bins[i+1]))
                    bin_medians.append(np.nanmedian(noise_powers[b_mask]))
            
            if len(bin_centers) > 2:
                bg_func = interp1d(bin_centers, bin_medians, kind='linear', fill_value="extrapolate")
                bg_model = bg_func(freq_uHz)
                bg_model = np.maximum(bg_model, np.min(bin_medians))
            else:
                bg_model = np.ones_like(power) * np.nanmedian(power)

        psd_whitened = power / bg_model
        
        sig_check_mask = (freq_uHz > numax - 3*dnu) & (freq_uHz < numax + 3*dnu)
        
        if np.any(sig_check_mask):
            t_obs = t[-1] - t[0]
            df = 11.574 / t_obs
            pixels_per_dnu = int(dnu / df)
            
            psd_smooth = gaussian_filter(psd_whitened, sigma=max(2, int(0.2 * pixels_per_dnu)))
            peak_height = np.percentile(psd_smooth[sig_check_mask], 95)
            snr_final = max(0, peak_height - 1.0)
        else:
            snr_final = 0.0
            
        is_detected = snr_final >= snr_threshold
        
        debug_data = {
            'freq': freq_uHz,
            'whitened': psd_whitened,
            'bg_model': bg_model,
            'raw_power': power,
            'numax': numax
        }
        
        return snr_final, is_detected, debug_data

    except Exception as e:
        print(f"Error: {e}")
        return 0.0, False, None

# --- PLOTTING FUNCTION (UPDATED) ---
def create_scatter_plot(db, show_trendline=False, show_snr_line=False):
    fig = go.Figure()
    
    # Base title
    title_text = "Magnetic Extinction: Activity vs Oscillation Amplitude"
    intersection_info = None

    if not db.empty:
        det = db[db['Detected']==True]
        nondet = db[db['Detected']==False]
        
        # 1. Base Layers
        fig.add_trace(go.Scatter(
            x=nondet['log_RHK'], y=nondet['SNR'], mode='markers', name='Suppressed (SNR < 2.0)', 
            text=nondet['Star_Name'], marker=dict(color='#ff6b6b', size=10, symbol='x')
        ))
        
        fig.add_trace(go.Scatter(
            x=det['log_RHK'], y=det['SNR'], mode='markers', name='Detected (SNR > 2.0)', 
            text=det['Star_Name'], marker=dict(color='#4ecdc4', size=12, line=dict(width=1, color='white'))
        ))

        # --- CALCULATE STATISTICS & TRENDLINE ---
        slope, intercept = None, None
        try:
            valid_db = db.dropna(subset=['log_RHK', 'SNR'])
            if len(valid_db) > 2:
                x_stat = valid_db['log_RHK'].astype(float)
                y_stat = valid_db['SNR'].astype(float)
                
                # Pearson and Spearman
                p_r, p_p = pearsonr(x_stat, y_stat)
                s_r, s_p = spearmanr(x_stat, y_stat)
                title_text += f"<br><sup>Pearson: r={p_r} (p={p_p}) | Spearman: r={s_r} (p={s_p})</sup>"
                
                # Calculate the linear regression for the slope
                slope, intercept = np.polyfit(x_stat, y_stat, 1)
        except Exception as e:
            print(f"Stats Error: {e}")
        
        # 2. Trendline Layer
        if show_trendline and slope is not None:
            x_range = np.linspace(x_stat.min(), x_stat.max(), 100)
            y_range = slope * x_range + intercept
            
            fig.add_trace(go.Scatter(
                x=x_range, 
                y=y_range, 
                mode='lines',
                name=f'Slope: {slope:.2f}',
                line=dict(color='yellow', width=2, dash='dash')
            ))
            
        # 3. Horizontal SNR Line & Intersection Math
        if show_snr_line:
            fig.add_hline(
                y=2.0, line_dash="solid", line_color="orange", 
                annotation_text="SNR = 2.0", annotation_position="top left"
            )
            
            # Calculate intersection if a slope exists (y = mx + c -> x = (y - c)/m)
            if slope is not None and slope != 0:
                intersection_x = (2.0 - intercept) / slope
                intersection_info = (intersection_x, 2.0)
                
                # Plot the intersection point visually
                fig.add_trace(go.Scatter(
                    x=[intersection_x], y=[2.0], mode='markers', name='Intersection Point',
                    marker=dict(color='white', size=14, symbol='star-diamond', line=dict(color='orange', width=2))
                ))

    fig.update_layout(
        template="plotly_dark", height=500, 
        xaxis_title="Magnetic Activity (log R'HK)", 
        yaxis_title="Seismic SNR (Whitened)",
        title=title_text,
        xaxis=dict(range=[-5.2, -4.15]), 
        yaxis=dict(rangemode="tozero")
    )
    return fig, intersection_info

# --- MAIN APP ---

def main():
    st.title("⚡ Magnetic Extinction Analyser")
    st.markdown("""
    **Hypothesis:** Strong magnetic activity suppresses solar-like oscillations.
    """)
    
    with st.sidebar:
        st.header("1. Upload Data")
        uploaded_files = st.file_uploader("Upload .fits files", type=["fits"], accept_multiple_files=True)
        
        try:
            # Robust Path Finding
            script_dir = os.path.dirname(os.path.abspath(__file__))
            csv_path   = os.path.join(script_dir, "mode_2.csv")
            df_config  = pd.read_csv(csv_path)
            df_config.columns = df_config.columns.str.strip()
            df_config['KIC'] = df_config['KIC'].astype(str)
            st.success(f"Config: {len(df_config)} stars loaded")
        except:
            st.error("Missing 'mode_2.csv'")
            df_config = pd.DataFrame()

        st.divider()
        st.header("2. Settings")
        snr_limit = st.number_input("SNR Threshold", value=2.0, step=0.1)
        
        st.divider()

        if st.button("Run Live Analysis", type="primary"):
            if df_config.empty:
                st.error("No config loaded.")
            else:
                st.session_state['population_db'] = pd.DataFrame()
                st.session_state['debug_storage'] = {}
                st.session_state['run_analysis'] = True

    # --- LAYOUT CONTAINERS ---
    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown("### 📡 Live Plot")
        plot_placeholder = st.empty()
        
    with col_right:
        st.markdown("### 📝 Latest Data")
        metric_placeholder = st.empty()
        # Placeholder for the toggle buttons and coordinate output
        toggle_placeholder = st.empty()

    # --- LIVE PROCESSING ---
    if 'run_analysis' in st.session_state and st.session_state['run_analysis']:
        if uploaded_files:
            progress_bar = st.progress(0)
            total = len(uploaded_files)

            for i, file in enumerate(uploaded_files):
                match = re.search(r'KIC_?(\d+)', file.name)
                if match:
                    kic = str(int(match.group(1)))
                    star_name = f"KIC {kic}"
                    row = df_config[df_config['KIC'] == kic]
                    
                    if not row.empty:
                        try:
                            nm = float(row.iloc[0]['numax'])
                            dn = float(row.iloc[0]['deltanu'])
                            if 'r_HK' in row.columns: rhk = float(row.iloc[0]['r_HK'])
                            elif 'log_RHK' in row.columns: rhk = float(row.iloc[0]['log_RHK'])
                            else: rhk = np.nan

                            with fits.open(file) as hdul:
                                data = hdul[1].data
                                cols = data.columns.names
                                if 'FLUX' in cols: f = data['FLUX']
                                elif 'PDCSAP_FLUX' in cols: f = data['PDCSAP_FLUX']
                                elif 'SAP_FLUX' in cols: f = data['SAP_FLUX']
                                else: f = None
                                
                                if f is not None:
                                    t = data['TIME']
                                    snr, detected, debug = calculate_masked_snr(t, f, nm, dn, snr_limit)
                                    
                                    new_row = {
                                        'Star_Name': star_name, 'KIC': kic,
                                        'log_RHK': rhk, 'SNR': snr,
                                        'Detected': detected
                                    }
                                    st.session_state['population_db'] = pd.concat([
                                        st.session_state['population_db'], 
                                        pd.DataFrame([new_row])
                                    ], ignore_index=True)
                                    st.session_state['debug_storage'][star_name] = debug
                                    
                                    # LIVE UPDATE
                                    fig, _ = create_scatter_plot(
                                        st.session_state['population_db'], 
                                        show_trendline=st.session_state['show_slope'],
                                        show_snr_line=st.session_state['show_snr_line']
                                    )
                                    plot_placeholder.plotly_chart(fig, use_container_width=True, key=f"live_plot_{i}")
                                    
                                    with metric_placeholder.container():
                                        st.metric(label="Current Star", value=star_name)
                                        st.metric(label="SNR", value=f"{snr:.2f}", delta="Detected" if detected else "Suppressed")

                        except Exception as e:
                            pass
                
                progress_bar.progress((i+1)/total)
            
            st.session_state['population_db'] = st.session_state['population_db'].drop_duplicates(subset=['KIC'], keep='last')
            progress_bar.empty()
            st.success("Analysis Complete!")
            st.session_state['run_analysis'] = False
            st.rerun()

    # --- FINAL STATE & INSPECTOR ---
    db = st.session_state['population_db']
    if not db.empty and not ('run_analysis' in st.session_state and st.session_state['run_analysis']):
        
        # Render the persistent plot (replaces the live plot)
        fig, intersection_coords = create_scatter_plot(
            db, 
            show_trendline=st.session_state['show_slope'],
            show_snr_line=st.session_state['show_snr_line']
        )
        plot_placeholder.plotly_chart(fig, use_container_width=True, key="final_plot")
        
        # Render the Toggle Buttons and Co-ordinates (only when finished)
        with toggle_placeholder.container():
            st.markdown("### 🎛️ Plot Controls")
            col_b1, col_b2 = st.columns(2)
            
            with col_b1:
                if st.button("📉 Toggle Slope", help="Show/Hide Trendline", use_container_width=True):
                    st.session_state['show_slope'] = not st.session_state['show_slope']
                    st.rerun()
            with col_b2:
                if st.button("➖ Toggle SNR=2.0", help="Show/Hide Threshold Line", use_container_width=True):
                    st.session_state['show_snr_line'] = not st.session_state['show_snr_line']
                    st.rerun()
            
            # Display intersection co-ordinates if available
            if st.session_state['show_snr_line'] and intersection_coords is not None:
                st.info(f"**📍 Expected Extinction Point**\n\nLog R'HK: `{intersection_coords[0]:.4f}`\nSNR: `{intersection_coords[1]}`")

        # Render final metrics
        with metric_placeholder.container():
             st.metric(label="Total Stars", value=len(db))
             det_count = len(db[db['Detected']==True])
             st.metric(label="Detected", value=det_count)
        
        # --- RAW DATA TABLE ---
        with st.expander("📋 Raw Data Table", expanded=True):
            st.dataframe(
                db,
                use_container_width=True,
                column_config={
                    "KIC": st.column_config.TextColumn("KIC ID"),
                    "log_RHK": st.column_config.NumberColumn("log R'HK", format="%.4f"),
                    "SNR": st.column_config.NumberColumn("SNR", format="%.2f"),
                    "Detected": st.column_config.CheckboxColumn("Detected?", default=False)
                }
            )
        
        with st.expander("Spectrum Inspector"):
            default_ix = 0
            
            sel = st.selectbox("Star:", db['Star_Name'].unique(), index=default_ix)
            
            if sel in st.session_state['debug_storage']:
                d = st.session_state['debug_storage'][sel]
                if d:
                    col1, col2 = st.columns(2)
                    nm = d['numax']
                    
                    with col1:
                        p1 = go.Figure()
                        p1.add_trace(go.Scatter(x=d['freq'], y=d['raw_power'], line=dict(color='gray', width=1), name='Raw PSD'))
                        p1.add_trace(go.Scatter(x=d['freq'], y=d['bg_model'], line=dict(color='yellow', width=2), name='Background Model'))
                        p1.update_xaxes(range=[nm-500, nm+500])
                        p1.update_layout(template="plotly_dark", height=300, title="Raw PSD & Background Fit")
                        st.plotly_chart(p1, use_container_width=True)
                    
                    with col2:
                        p2 = go.Figure()
                        p2.add_trace(go.Scatter(x=d['freq'], y=d['whitened'], line=dict(color='cyan', width=1), name='Whitened'))
                        p2.add_hline(y=1.0, line_color='red', line_dash='dash', annotation_text="Noise Floor")
                        p2.update_xaxes(range=[nm-500, nm+500])
                        p2.update_layout(template="plotly_dark", height=300, title="Whitened Signal")
                        st.plotly_chart(p2, use_container_width=True)

if __name__ == "__main__":
    main()