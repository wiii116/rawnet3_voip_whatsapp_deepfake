
# streamlit_app.py — VoIP/WhatsApp Deepfake Detector
# Jalankan: streamlit run streamlit_app.py
import streamlit as st, torch, numpy as np
import librosa, librosa.display, matplotlib.pyplot as plt
import tempfile, os
from pathlib import Path
from inference import preprocess_for_inference, predict, load_model

st.set_page_config(page_title="WhatsApp Deepfake Detector", page_icon="📱", layout="centered")
st.title("📱 WhatsApp Audio Deepfake Detector")
st.markdown("""
Mendeteksi apakah audio merupakan suara **asli** atau **deepfake/spoofed**,
dengan simulasi karakteristik saluran **VoIP/WhatsApp** (Opus Wideband).

| Pipeline | Detail |
|---|---|
| Bandwidth | 50–7000 Hz (Wideband) |
| Codec | Opus (simulated artifacts) |
| Noise | Pink/Ambient SNR 25 dB |
""")
st.divider()

@st.cache_resource
def get_model():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, cfg = load_model('deploy/rawnet3_voip_weights.pt',
                             'deploy/config.json', device)
    return model, cfg, device

with st.spinner("Memuat model..."):
    model, cfg, device = get_model()
st.success(f"✅ Model siap | Device: {device.upper()} | Pipeline: VoIP/WhatsApp")

# ── Bitrate selector ──
bitrate = st.selectbox("Kondisi Jaringan (Opus Bitrate):",
                        ['high (wifi/4G baik)', 'medium (normal)', 'low (2G/buruk)'],
                        index=1)
bm = bitrate.split()[0]

st.subheader("📤 Upload File Audio")
uploaded = st.file_uploader("Upload .wav / .flac / .mp3", type=['wav','flac','mp3'])

if uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.read()); tmp_path = tmp.name

    st.audio(uploaded)
    audio_raw, sr = librosa.load(tmp_path, sr=None)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    t = np.linspace(0, len(audio_raw)/sr, len(audio_raw))
    axes[0].plot(t, audio_raw, lw=0.5, color='steelblue')
    axes[0].set_title('Waveform'); axes[0].set_xlabel('Waktu (s)')
    mel = librosa.feature.melspectrogram(y=audio_raw, sr=sr, n_mels=64, fmax=7000)
    librosa.display.specshow(librosa.power_to_db(mel, ref=np.max),
                              sr=sr, x_axis='time', y_axis='mel',
                              fmax=7000, ax=axes[1], cmap='magma')
    axes[1].set_title('Mel-Spectrogram (Wideband)')
    plt.tight_layout(); st.pyplot(fig)

    if st.button("🔍 Analisis Audio (VoIP/WhatsApp)", type="primary"):
        with st.spinner("Mensimulasikan VoIP channel & menganalisis..."):
            tensor = preprocess_for_inference(tmp_path, bitrate_mode=bm, snr_db=25.0)
            result = predict(model, tensor, device)

        st.divider(); st.subheader("📊 Hasil Deteksi")
        if result['label'] == 'bonafide':
            st.success(f"✅ BONAFIDE — Suara Asli (Confidence: {result['confidence']:.1%})")
        else:
            st.error(f"⚠️ SPOOFED — Deepfake Terdeteksi (Confidence: {result['confidence']:.1%})")

        c1, c2 = st.columns(2)
        c1.metric('P(Bonafide)', f"{result['prob_bonafide']:.4f}")
        c2.metric('P(Spoofed)',  f"{result['prob_spoofed']:.4f}")
        st.progress(result['prob_bonafide'], text=f"Bonafide: {result['prob_bonafide']:.1%}")
        st.progress(result['prob_spoofed'],  text=f"Spoofed:  {result['prob_spoofed']:.1%}")

    os.unlink(tmp_path)

st.divider()
st.caption("Model: RawNet3-GatedConvNext | Dataset: ASVspoof 2021 DF | Pipeline: VoIP/WhatsApp (Opus)")
