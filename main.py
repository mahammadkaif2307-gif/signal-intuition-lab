import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.title("Signal Intuition Lab")

st.sidebar.header("Signal Controls")

signal_type = st.sidebar.selectbox(
    "Choose Signal Type",
    ("Step Signal", "Sinusoidal Signal")
)

t = np.linspace(-1, 1, 500)

# Generate signal
if signal_type == "Step Signal":
    signal = np.where(t >= 0, 1, 0)
    title = "Step Signal"
else:
    freq = st.sidebar.slider("Frequency (Hz)", 1, 10, 2)
    signal = np.sin(2 * np.pi * freq * t)
    title = f"Sinusoidal Signal (f = {freq} Hz)"

# ---- TIME DOMAIN ----
plt.figure()
plt.plot(t, signal)
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.title(title)
plt.grid(True)
st.pyplot(plt)

# ---- FREQUENCY DOMAIN ----
st.subheader("Frequency Domain (FFT)")

fft_vals = np.fft.fft(signal)
fft_freq = np.fft.fftfreq(len(fft_vals), t[1] - t[0])

positive = fft_freq >= 0

plt.figure()
plt.plot(fft_freq[positive], np.abs(fft_vals[positive]))
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Spectrum")
plt.grid(True)
st.pyplot(plt)

from scipy import signal as sp_signal

st.subheader("Filter Playground")

filter_type = st.selectbox(
    "Choose Filter Type",
    ("None", "Low Pass", "High Pass")
)

cutoff = st.slider("Cutoff Frequency (Hz)", 1, 20, 5)

fs = 1 / (t[1] - t[0])  # Sampling frequency

if filter_type == "Low Pass":
    b, a = sp_signal.butter(4, cutoff / (fs / 2), btype='low')
    filtered_signal = sp_signal.filtfilt(b, a, signal)

elif filter_type == "High Pass":
    b, a = sp_signal.butter(4, cutoff / (fs / 2), btype='high')
    filtered_signal = sp_signal.filtfilt(b, a, signal)

else:
    filtered_signal = signal

plt.figure()
plt.plot(t, filtered_signal)
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.title(f"Filtered Signal ({filter_type})")
plt.grid(True)
st.pyplot(plt)

st.subheader("Filtered Signal Frequency Domain")

fft_filt = np.fft.fft(filtered_signal)
fft_freq = np.fft.fftfreq(len(fft_filt), t[1] - t[0])

pos = fft_freq >= 0

plt.figure()
plt.plot(fft_freq[pos], np.abs(fft_filt[pos]))
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Filtered Frequency Spectrum")
plt.grid(True)
st.pyplot(plt)
