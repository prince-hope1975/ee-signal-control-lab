"""Digital signal processing, RLC/control analysis, and telemetry anomaly detection."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class SystemMetrics:
    natural_freq_rad_s: float
    damping_ratio: float
    dc_gain: float
    poles: tuple[complex, complex]
    is_stable: bool
    overshoot_pct: float
    settling_time_2pct_s: float


def analyze_second_order_rlc(r_ohm: float, l_henry: float, c_farad: float) -> SystemMetrics:
    """Analyze series RLC low-pass transfer function H(s) = 1 / (L*C*s^2 + R*C*s + 1)."""
    if r_ohm < 0 or l_henry <= 0 or c_farad <= 0:
        raise ValueError("R must be >= 0, and L, C must be > 0.")

    wn = 1.0 / math.sqrt(l_henry * c_farad)
    zeta = (r_ohm / 2.0) * math.sqrt(c_farad / l_henry)

    disc = zeta * zeta - 1.0
    if disc >= 0:
        sq = math.sqrt(disc)
        p1 = complex(-wn * (zeta - sq), 0.0)
        p2 = complex(-wn * (zeta + sq), 0.0)
        overshoot = 0.0
    else:
        sq = math.sqrt(-disc)
        p1 = complex(-wn * zeta, wn * sq)
        p2 = complex(-wn * zeta, -wn * sq)
        overshoot = 100.0 * math.exp(-math.pi * zeta / sq)

    is_stable = (p1.real < 0.0) and (p2.real < 0.0)
    settling = (4.0 / (zeta * wn)) if (zeta > 0 and is_stable) else math.inf

    return SystemMetrics(
        natural_freq_rad_s=wn,
        damping_ratio=zeta,
        dc_gain=1.0,
        poles=(p1, p2),
        is_stable=is_stable,
        overshoot_pct=overshoot,
        settling_time_2pct_s=settling,
    )


def rlc_bode(
    r_ohm: float,
    l_henry: float,
    c_farad: float,
    freqs_hz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Bode magnitude (dB) and phase (degrees) for series RLC low-pass filter."""
    w = 2.0 * np.pi * freqs_hz
    s = 1j * w
    h = 1.0 / (l_henry * c_farad * (s**2) + r_ohm * c_farad * s + 1.0)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))
    phase_deg = np.degrees(np.angle(h))
    return mag_db, phase_deg


def rlc_step_response(
    r_ohm: float,
    l_henry: float,
    c_farad: float,
    t: np.ndarray,
) -> np.ndarray:
    """Compute closed-form unit step response y(t) for series RLC low-pass circuit."""
    m = analyze_second_order_rlc(r_ohm, l_henry, c_farad)
    wn = m.natural_freq_rad_s
    z = m.damping_ratio
    if z < 1.0 - 1e-9:
        wd = wn * math.sqrt(1.0 - z * z)
        phi = math.acos(z)
        return 1.0 - (np.exp(-z * wn * t) / math.sqrt(1.0 - z * z)) * np.sin(wd * t + phi)
    if abs(z - 1.0) <= 1e-9:
        return 1.0 - np.exp(-wn * t) * (1.0 + wn * t)
    s1 = -wn * (z - math.sqrt(z * z - 1.0))
    s2 = -wn * (z + math.sqrt(z * z - 1.0))
    return 1.0 + (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s1 - s2)


def design_fir_lowpass(cutoff_hz: float, sample_rate_hz: float, num_taps: int) -> np.ndarray:
    """Design linear-phase Hamming-windowed sinc FIR low-pass filter (odd num_taps)."""
    if num_taps < 3 or num_taps % 2 == 0:
        raise ValueError("num_taps must be an odd integer >= 3.")
    if not (0.0 < cutoff_hz < sample_rate_hz / 2.0):
        raise ValueError("cutoff_hz must be strictly between 0 and Nyquist.")

    fc = cutoff_hz / sample_rate_hz
    m = num_taps - 1
    n = np.arange(num_taps) - m / 2.0
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    window = np.hamming(num_taps)
    coeffs = h * window
    return coeffs / np.sum(coeffs)


def apply_fir(signal: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Apply causal 1D FIR filter using direct convolution."""
    return np.convolve(signal, coeffs, mode="same")


def compute_fft_magnitude(signal: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Return one-sided FFT frequencies (Hz) and normalized magnitude spectrum."""
    n = len(signal)
    if n < 2:
        raise ValueError("Signal must contain at least 2 samples.")
    window = np.hanning(n)
    spec = np.fft.rfft(signal * window)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
    mag = (2.0 / np.sum(window)) * np.abs(spec)
    return freqs, mag


@dataclass(frozen=True)
class TelemetryAlert:
    index: int
    value: float
    predicted: float
    residual_z: float


def detect_sensor_spoofing(
    samples: Sequence[float],
    process_var: float = 1e-3,
    measurement_var: float = 1e-2,
    z_threshold: float = 4.0,
    warmup: int = 10,
) -> list[TelemetryAlert]:
    """
    1D Kalman innovation detector for telemetry spoofing and step-injection faults.

    Flags samples whose normalized innovation (residual / sqrt(S)) exceeds z_threshold
    after warmup, without updating state on rejected spoofed measurements.
    """
    if len(samples) == 0:
        return []
    x_hat = float(samples[0])
    p = 1.0
    alerts: list[TelemetryAlert] = []

    for i, raw in enumerate(samples):
        z = float(raw)
        p_pred = p + process_var
        innovation = z - x_hat
        s_var = p_pred + measurement_var
        z_score = abs(innovation) / math.sqrt(s_var)

        if i >= warmup and z_score > z_threshold:
            alerts.append(TelemetryAlert(index=i, value=z, predicted=x_hat, residual_z=z_score))
            # Gate out spoofed reading from state update
            p = p_pred
            continue

        k = p_pred / s_var
        x_hat = x_hat + k * innovation
        p = (1.0 - k) * p_pred

    return alerts
