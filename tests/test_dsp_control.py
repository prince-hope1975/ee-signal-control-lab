"""Unit tests for RLC control metrics, FIR filtering, FFT spectrum, and Kalman spoofing detection."""
import math
import unittest

import numpy as np

from ee_lab import (
    analyze_second_order_rlc,
    apply_fir,
    compute_fft_magnitude,
    design_fir_lowpass,
    detect_sensor_spoofing,
    rlc_bode,
    rlc_step_response,
)


class TestRLCControl(unittest.TestCase):
    def test_underdamped_metrics_and_stability(self):
        # R=10 ohm, L=10 mH, C=100 uF => wn=1000 rad/s, zeta=0.5
        m = analyze_second_order_rlc(r_ohm=10.0, l_henry=10e-3, c_farad=100e-6)
        self.assertAlmostEqual(m.natural_freq_rad_s, 1000.0, places=5)
        self.assertAlmostEqual(m.damping_ratio, 0.5, places=5)
        self.assertTrue(m.is_stable)
        self.assertAlmostEqual(m.overshoot_pct, 16.303, places=2)
        self.assertAlmostEqual(m.settling_time_2pct_s, 0.008, places=5)

    def test_bode_dc_and_high_freq_rolloff(self):
        freqs = np.array([1.0, 159.155, 15915.5])  # ~0.006*fn, fn, 100*fn
        mag_db, phase_deg = rlc_bode(10.0, 10e-3, 100e-6, freqs)
        self.assertAlmostEqual(mag_db[0], 0.0, places=2)
        self.assertAlmostEqual(phase_deg[1], -90.0, places=1)
        # 2nd order rolls off at -40 dB/decade => ~ -80 dB at 100x natural freq
        self.assertLess(mag_db[2], -78.0)

    def test_step_response_converges_to_unity(self):
        t = np.linspace(0.0, 0.05, 500)
        y = rlc_step_response(10.0, 10e-3, 100e-6, t)
        self.assertAlmostEqual(y[0], 0.0, places=5)
        self.assertAlmostEqual(y[-1], 1.0, places=3)
        self.assertGreater(np.max(y), 1.15)


class TestFIRAndFFT(unittest.TestCase):
    def test_fir_attenuates_high_frequency_tone(self):
        fs = 2000.0
        t = np.arange(0, 1.0, 1.0 / fs)
        low = np.sin(2 * np.pi * 50.0 * t)
        high = np.sin(2 * np.pi * 600.0 * t)
        coeffs = design_fir_lowpass(cutoff_hz=200.0, sample_rate_hz=fs, num_taps=61)
        filtered = apply_fir(low + high, coeffs)

        freqs, mag = compute_fft_magnitude(filtered[100:-100], fs)
        low_amp = mag[np.argmin(np.abs(freqs - 50.0))]
        high_amp = mag[np.argmin(np.abs(freqs - 600.0))]
        self.assertGreater(low_amp, 0.9)
        self.assertLess(high_amp, 0.02)

    def test_invalid_fir_params_raise(self):
        with self.assertRaises(ValueError):
            design_fir_lowpass(100.0, 1000.0, num_taps=20)
        with self.assertRaises(ValueError):
            design_fir_lowpass(600.0, 1000.0, num_taps=21)


class TestTelemetrySpoofingDetector(unittest.TestCase):
    def test_flags_injected_spike_without_corrupting_state(self):
        rng = np.random.default_rng(42)
        baseline = 5.0 + rng.normal(0.0, 0.05, size=80)
        baseline[40] = 8.5  # spoofed sensor injection
        baseline[41] = 8.7  # sustained spoof burst

        alerts = detect_sensor_spoofing(baseline, process_var=1e-4, measurement_var=5e-3, z_threshold=4.5)
        flagged = [a.index for a in alerts]
        self.assertIn(40, flagged)
        self.assertIn(41, flagged)
        self.assertTrue(all(idx in (40, 41) for idx in flagged))


if __name__ == "__main__":
    unittest.main()
