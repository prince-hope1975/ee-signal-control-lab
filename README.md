# EE Signal, Control & Telemetry Security Lab

Python and MATLAB reference implementations for second-order RLC control analysis, FIR low-pass filtering with FFT verification, and Kalman innovation gating for sensor spoofing detection.

## Modules

- **RLC control and Bode analysis (`src/ee_lab/dsp_control.py`, `matlab/rlc_bode_analysis.m`).** Computes natural frequency, damping ratio, poles, stability, percent overshoot, 2% settling time, Bode magnitude/phase, and closed-form unit step response for a series RLC low-pass circuit.
- **FIR filter and FFT spectrum (`src/ee_lab/dsp_control.py`, `matlab/fir_spectral_filter.m`).** Designs linear-phase Hamming-windowed sinc FIR low-pass filters and verifies stopband attenuation with one-sided Hann-windowed FFTs.
- **Telemetry spoofing detector (`detect_sensor_spoofing`).** Implements a 1D Kalman innovation filter that flags injected sensor spikes exceeding a normalized residual z-score threshold while gating spoofed readings out of state updates.

## Run tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## MATLAB / Octave scripts

Run the mirrored `.m` scripts in `matlab/` to reproduce the Bode plot and filtered FFT spectrum:

```matlab
run('matlab/rlc_bode_analysis.m')
run('matlab/fir_spectral_filter.m')
```
