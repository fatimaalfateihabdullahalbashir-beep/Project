import streamlit as st
import numpy as np
import pandas as pd
import neurokit2 as nk
from scipy import signal
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
import tempfile

# 1. BRANDING & UI
st.set_page_config(page_title="BioSpectra OmniLab Ultra", layout="wide")
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #e0e0e0; }
    div[data-testid="stMetric"] {
        background-color: #161b22; border: 1px solid #30363d;
        border-radius: 12px; padding: 15px;
    }
    </style>
    """, unsafe_allow_html=True)


# 2. CORE ENGINE
def generate_realistic_signal(sig_type, fs, duration, hr):
    t = np.linspace(0, duration, int(fs * duration))
    if "ECG" in sig_type:
        clean = nk.ecg_simulate(duration=duration, sampling_rate=fs, heart_rate=hr)
    elif "EEG" in sig_type:
        pink_noise = np.random.normal(0, 0.15, len(t))
        # Combining core brain frequencies
        clean_eeg = (1.2 * np.sin(2 * np.pi * 2 * t) +  # Delta
                     0.7 * np.sin(2 * np.pi * 6 * t) +  # Theta
                     1.5 * np.sin(2 * np.pi * 10 * t) +  # Alpha
                     0.4 * np.sin(2 * np.pi * 20 * t))  # Beta
        clean = signal.detrend(pink_noise + clean_eeg)
    elif "EMG" in sig_type:
        clean = nk.emg_simulate(duration=duration, sampling_rate=fs)
    elif "PPG" in sig_type:
        clean = nk.ppg_simulate(duration=duration, sampling_rate=fs, heart_rate=hr)
    elif "EDA" in sig_type:  # EDA
        clean = nk.eda_simulate(duration=duration, sampling_rate=fs)
        clean = clean - np.mean(clean)
    return clean, t

def inject_complex_noise(sig, fs, n_rand, n_power, n_drift, spec_params, sig_type):
    t = np.linspace(0, len(sig) / fs, len(sig))
    noisy = sig.copy()

    # 1. الضجيج العام (يطبق على الكل)
    noisy += n_rand * np.random.uniform(-1, 1, len(sig))
    noisy += n_power * np.sin(2 * np.pi * 50 * t)
    noisy += n_drift * np.sin(2 * np.pi * 0.1 * t)

    # 2. تخصيص الضجيج بناءً على نوع الإشارة (sig_type)

    # --- إشارة القلب ECG ---
    if "ECG" in sig_type and 'n_motion' in spec_params:
        noisy += spec_params['n_motion'] * np.cumsum(np.random.randn(len(sig)) * 0.05)


     # --- إشارة الدماغ EEG ---
    if "EEG" in sig_type and spec_params.get('n_blink', 0) > 0:
         blink_points = np.zeros(len(sig))
         interval = int(fs * 3)
         blink_points[::interval] = spec_params['n_blink']
         kernel = np.exp(-np.linspace(-2, 2, 100) ** 2)
         noisy += np.convolve(blink_points, kernel, mode='same')

      # --- إشارة العضلات EMG ---
    if "EMG" in sig_type:
        if 'n_crosstalk' in spec_params:
            noisy += spec_params['n_crosstalk'] * np.random.normal(0, 1, len(sig)) * np.sin(2 * np.pi * 60 * t)
        if 'n_electrode' in spec_params:  # إضافة نويز حركة الأقطاب
            noisy += spec_params['n_electrode'] * np.random.normal(0, 0.5, len(sig))

    # --- إشارة نبض الإصبع PPG ---
    if "PPG" in sig_type:
        if 'n_light' in spec_params:  # ضوء محيط (Ambient Light)
            noisy += spec_params['n_light'] * np.sin(2 * np.pi * 120 * t)
        if 'n_motion_ppg' in spec_params:  # حركة الإصبع
            noisy += spec_params['n_motion_ppg'] * np.sin(2 * np.pi * 0.5 * t)

    # --- إشارة استجابة الجلد EDA ---
    if "EDA" in sig_type:
        if 'n_quant' in spec_params:  # التكميم (Quantization)
            noisy = np.round(noisy * spec_params['n_quant']) / spec_params['n_quant']
        if 'n_emg_cont' in spec_params:  # تداخل العضلات
            noisy += spec_params['n_emg_cont'] * np.random.normal(0, 0.1, len(sig))

    return noisy

# 3. SIDEBAR (تم ضبط الإزاحة هنا)
with st.sidebar:
    st.title("🛡️ OmniLab Control")
    source = st.radio("Signal Source:", ["Simulation", "Upload CSV"])
    sig_choice = st.selectbox("Select Bio-Signal:", ["ECG ❤️", "EEG 🧠", "EMG 💪", "PPG 🩸", "EDA 💧"])

    fs = st.slider("Sampling Rate (Hz)", 100, 1000, 500)
    duration = st.slider("Duration (sec)", 5, 20, 10)
    hr = st.slider("Heart Rate (BPM)", 40, 160, 75)

    st.divider()
    st.subheader("⚠️ Noise Laboratory")
    n_rand = st.slider("Random (Uniform) Noise", 0.0, 0.1, 0.5)
    n_power = st.slider("Power Line (50Hz) Interference", 0.0, 2.0, 0.0)
    n_drift = st.slider("Baseline Drift / Wander", 0.0, 0.2, 0.0)

    spec_params = {}
    if "ECG" in sig_choice:
        spec_params['n_motion'] = st.slider("Motion Artifacts (ECG)", 0.0, 5.0, 0.0)
    elif "EEG" in sig_choice:
        spec_params['n_blink'] = st.slider("Eye Blink Intensity (EEG)", 0.0, 10.0, 0.0)
    elif "EMG" in sig_choice:
        spec_params['n_crosstalk'] = st.slider("Crosstalk (Other Muscles)", 0.0, 2.0, 0.0)
        spec_params['n_shift'] = st.slider("Electrode Shift Artifacts", 0.0, 5.0, 0.0)
    elif "PPG" in sig_choice:
        spec_params['n_light'] = st.slider("Ambient Light Interference", 0.0, 2.0, 0.0)
        spec_params['n_motion_ppg'] = st.slider("Motion Artifacts (PPG)", 0.0, 5.0, 0.0)
    elif "EDA" in sig_choice:
        spec_params['n_quant'] = st.select_slider("Quantization (Bit-depth)", [100, 50, 20, 10, 5])
        spec_params['n_emg_cont'] = st.slider("EMG Contamination", 0.0, 2.0, 0.0)
        spec_params['n_polar'] = st.slider("Electrode Polarization", 0.0, 2.0, 0.0)
    st.divider()
    st.subheader("🛠️ DSP Toolbox")
    use_hp = st.checkbox("High Pass", value=True)
    hp_cut = st.number_input("HP Cut-off", 0.1, 5.0, 0.5)
    use_lp = st.checkbox("Low Pass", value=True)
    lp_cut = st.number_input("LP Cut-off", 5.0, 500.0, 40.0)
    use_notch = st.checkbox("Notch Filter (50Hz)")
    f_order = st.slider("Filter Order", 2, 8, 4)

    st.divider()
# رسائل مخصصة حسب نوع الإشارة
    if "ECG" in sig_choice:
        if hp_cut > 1.0:
          st.error("🚫 Clinical Alert: High Pass too high.")

    elif "EEG" in sig_choice:
        if not use_hp:
          st.warning("🧠 Enable HP (0.5Hz).")
        if not use_lp:
           st.warning("🧠 Enable LP (35-40Hz).")
        if lp_cut > 100:
           st.error("🚫 High LP may introduce EMG noise.")

    elif "EMG" in sig_choice:
         if hp_cut < 10:
            st.info("💪 Increase HP to 20Hz.")
         if lp_cut < 150:
            st.warning("⚠️ LP too low for EMG.")

    elif "PPG" in sig_choice:
        if hp_cut > 0.5:
           st.error("🩸 HP too high for PPG.")
        if lp_cut > 20:
           st.info("💡 LP 10-15Hz recommended.")

    elif "EDA" in sig_choice:
       if hp_cut > 0.1:
         st.error("🚫 HP too high for EDA.")

    hp_status = "Active" if use_hp else "Off"
    lp_status = "Active" if use_lp else "Off"
    st.markdown(f"**HP Status:** {hp_status}")
    st.markdown(f"**LP Status:** {lp_status}")


def apply_filters(signal_in, fs, use_hp, hp_cut, use_lp, lp_cut, use_notch, order):
    from scipy import signal
    signal_out = np.array(signal_in).copy()
    nyquist = 0.5 * fs

    try:
        if use_notch:
            b, a = signal.iirnotch(50, 30, fs)
            signal_out = signal.filtfilt(b, a, signal_out)

        if use_hp:
            b, a = signal.butter(order, hp_cut, btype='high', fs=fs)
            signal_out = signal.filtfilt(b, a, signal_out)

        if use_lp:
            b, a = signal.butter(order, lp_cut, btype='low', fs=fs)
            signal_out = signal.filtfilt(b, a, signal_out)

    except Exception as e:
        st.error(f"Filtering Error: {e}")

    return signal_out


def compute_metrics(clean, noisy, processed):
    snr_in = 10 * np.log10(np.var(clean) / np.var(noisy - clean))
    snr_out = 10 * np.log10(np.var(clean) / np.var(processed - clean))
    recovery = (1 - (np.std(processed - clean) / np.std(noisy - clean))) * 100

    return snr_in, snr_out, max(0, recovery)


# Generate / Load
if source == "Simulation":
    clean_sig, t_axis = generate_realistic_signal(sig_choice, fs, duration, hr)
else:
    file = st.file_uploader("Upload CSV")
    if file:
        df = pd.read_csv(file)
        clean_sig = df.iloc[:, 0].values
        t_axis = np.linspace(0, len(clean_sig) / fs, len(clean_sig))
    else:
        st.stop()

# Noise Injection
noisy_sig = inject_complex_noise(clean_sig, fs, n_rand, n_power, n_drift, spec_params, sig_choice)

# Apply Filters
processed_sig = apply_filters(
    noisy_sig, fs,
    use_hp, hp_cut,
    use_lp, lp_cut,
    use_notch,
    f_order
)

# Compute Metrics
snr_in, snr_out, recovery = compute_metrics(clean_sig, noisy_sig, processed_sig)

# 5. VISUALIZATION
m1, m2, m3, m4 = st.columns(4)
m1.metric("Input SNR", f"{snr_in:.1f} dB")
m2.metric("Output SNR", f"{snr_out:.1f} dB")
m3.metric("Recovery", f"{max(0, recovery):.1f}%")
m4.metric("Grade", "A" if recovery > 80 else "B" if recovery > 50 else "C")
# ==========================================
# 5.2 AI TUTOR & CLINICAL INSIGHTS (أضفي هذا الجزء هنا)
# ==========================================

st.divider()
st.subheader("🤖 AI Clinical Assistant & Tutor")

# مصفوفة البيانات الأكاديمية (Academic Database)
tutor_data = {
    "ECG ❤️": {
        "feature": "R-Peak Detection & HRV (Heart Rate Variability)",
        "meaning": "Measures the time variation between heartbeats.",
        "value": "High HRV indicates a healthy, adaptive heart. Low HRV is a primary biomarker for stress.",
        "caution": "Keep HP filter < 1Hz to avoid 'False ST-segment elevation' (Wrong Heart Attack Diagnosis)."
    },
    "EEG 🧠": {
        "feature": "Alpha/Beta Frequency Ratio",
        "meaning": "Balance between relaxation (Alpha) and active focus (Beta).",
        "value": "Used in Neuro-feedback to treat ADHD and monitor sleep stages or anesthesia depth.",
        "caution": "Filtering 50Hz with Notch might affect high-frequency Gamma oscillations."
    },
    "EMG 💪": {
        "feature": "RMS (Root Mean Square) Amplitude",
        "meaning": "Represents the overall power of muscle contraction.",
        "value": "Directly used to control bionic prosthetic limbs based on muscle firing intensity.",
        "caution": "EMG is stochastic; ensure LP is at least 400Hz to capture all motor unit potentials."
    },
    "PPG 🩸": {
        "feature": "PAT (Pulse Arrival Time)",
        "meaning": "Time taken for the pulse wave to travel from the heart to the finger.",
        "value": "A breakthrough feature for 'Cuffless Blood Pressure' estimation in wearables.",
        "caution": "Very sensitive to motion; high HP filter (>0.5Hz) will distort the Dicrotic Notch."
    },
    "EDA 💧": {
        "feature": "SCR (Skin Conductance Response)",
        "meaning": "Rapid spikes in skin sweat due to sympathetic nervous system arousal.",
        "value": "The core of 'Lie Detection' and emotional response studies (Stress/Fear).",
        "caution": "EDA is near-DC; using a standard 0.5Hz HP filter will completely flatten the signal."
    }
}

fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=("🔴 Noisy Signal", "🔵 Filtered Signal", "📊 Frequency Domain (PSD)"))

fig.add_trace(go.Scatter(x=t_axis, y=noisy_sig, name="Noisy", line=dict(color='#ff4b4b')), row=1, col=1)
fig.add_trace(go.Scatter(x=t_axis, y=processed_sig, name="Filtered", line=dict(color='#00f2ff')), row=2, col=1)

freqs, psd_n = signal.welch(noisy_sig, fs, nperseg=int(fs * 2))
_, psd_p = signal.welch(processed_sig, fs, nperseg=int(fs * 2))
max_freq_view = 200
mask = freqs <= 60
fig.add_trace(go.Scatter(x=freqs[mask], y=10 * np.log10(psd_n[mask]), name="Noisy PSD", line=dict(color='gray')), row=3,
              col=1)
fig.add_trace(
    go.Scatter(x=freqs[mask], y=10 * np.log10(psd_p[mask]), name="Clean PSD", fill='tozeroy', line=dict(color='cyan')),
    row=3, col=1)
fig.update_xaxes(title_text="Time (sec)", range=[0, duration], row=1, col=1)
fig.update_xaxes(title_text="Time (sec)", range=[0, duration], row=2, col=1)
fig.update_xaxes(title_text="Frequency (Hz)", row=3, col=1)
fig.update_yaxes(title_text="Power (dB/Hz)", row=3, col=1)
# ضبط الهوامش والارتفاع لملء الشاشة
fig.update_layout(
    height=900,
    margin=dict(l=20, r=20, t=50, b=20),
    template="plotly_dark",
    showlegend=True)
st.plotly_chart(fig, use_container_width=True)

# 1. قسم اقتراحات الفلتر (AI Filter Recommendation)
with st.container():
    col_rec, col_stat = st.columns([2, 1])

    with col_rec:
        st.markdown("#### 💡 AI Filter Recommendation")
        if n_power > 0 and not use_notch:
            st.warning("⚠️ **Action Required:** Power-line hum detected (50Hz). Please enable **Notch Filter**.")
        if n_drift > 0 and (not use_hp or hp_cut < 0.1):

            st.info("🌊 Baseline Drift detected. Increase HP to 0.5Hz.")
            # رسائل مخصصة حسب نوع الإشارة والفلتر المختار
            if "ECG" in sig_choice and hp_cut > 1.0:
                st.error("🚫 **Clinical Alert:** High Pass is too high! Risk of False ST-segment distortion.")

            elif "EEG" in sig_choice:
                if not use_hp: st.warning("🧠 **EEG Tip:** Enable HP (0.5Hz) to remove slow DC-offset artifacts.")
                if not use_lp: st.warning("🧠 **Frequency Tip:** Enable LP (35-40Hz) to clearly see Alpha/Beta waves.")
                if lp_cut > 100:
                   st.error("🚫 **Noise Risk:** High LP will let muscle noise (EMG) contaminate brain waves.")

            elif "EMG" in sig_choice:
                if hp_cut < 10: st.info("💪 **EMG Tip:** Increase HP to 20Hz to remove heart-beat (ECG) interference.")
                if lp_cut < 150:
                   st.warning("⚠️ **Data Loss:** EMG energy is between 20-500Hz. LP is too low.")

            elif "PPG" in sig_choice:
                if hp_cut > 0.5: st.error("🩸 **Distortion:** PPG is very slow. HP > 0.5Hz will destroy the pulse shape.")
            if lp_cut > 20:
                st.info("💡 **PPG Tip:** Set LP to 10-15Hz for a clean, diagnostic pulse wave.")
            elif "EDA" in sig_choice and hp_cut > 0.1:
                st.error("🚫 **Signal Loss:** EDA is a slow signal. HP > 0.1Hz will delete your data.")

            # رسالة النجاح إذا كانت الإعدادات مثالية
            if (use_hp and use_lp) or (recovery > 80):
                st.success(f"✅ **Optimal:** Filtering for {sig_choice} is within clinical standards.")

    with col_stat:
            st.markdown("#### 📊 Signal Grade")
            if recovery > 80:
                st.markdown("<h3 style='color:#00ff88;'>✅ EXCELLENT</h3>", unsafe_allow_html=True)
            elif recovery > 50:
                st.markdown("<h3 style='color:#ffee00;'>⚠️ FAIR</h3>", unsafe_allow_html=True)
            else:
                st.markdown("<h3 style='color:#ff4b4b;'>❌ POOR</h3>", unsafe_allow_html=True)

            # 2. قسم المعلم الأكاديمي (AI Academic Tutor)
    with st.expander("🎓 AI Academic Tutor - Learn more about this signal"):
             current_info = tutor_data.get(sig_choice, {})

             c1, c2 = st.columns(2)
    with c1:
         st.markdown(f"**🔍 Main Feature:** \n {current_info['feature']}")
         st.markdown(f"**📈 Significance:** \n {current_info['meaning']}")
    with c2:
         st.markdown(f"**🏥 Clinical Value:** \n {current_info['value']}")
         st.markdown(f"**⚠️ Critical Note:** \n {current_info['caution']}")

            # 6. EXPORT
    c_pdf, c_csv = st.columns(2)
    with c_csv:
         st.download_button("📥 Download Clean CSV", pd.DataFrame(processed_sig).to_csv(), "clean_data.csv")

    with c_pdf:
         if st.button("📄 Generate Lab Report"):
            temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            doc = SimpleDocTemplate(temp_pdf.name, pagesize=A4)
            elements = [Paragraph(f"BioSpectra Report: {sig_choice}", ParagraphStyle('Header', fontSize=18)),
                 Spacer(1, 12),
                 paragraph(f"Input SNR: {snr_in:.2f} dB", ParagraphStyle('Normal')),
                 Paragraph(f"Output SNR: {snr_out:.2f} dB", ParagraphStyle('Normal')),
                 Paragraph(f"Recovery: {recovery:.2f} %", ParagraphStyle('Normal'))]
            doc.build(elements)
            with open(temp_pdf.name, "rb") as f:
                 st.download_button("Download PDF", f, file_name="BioReport.pdf")