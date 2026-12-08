% Series RLC Low-Pass Control & Bode Analysis (MATLAB / Octave compatible)
% Mirrors src/ee_lab/dsp_control.py for cross-validation.

R = 10;          % Ohms
L = 10e-3;       % Henry
C = 100e-6;      % Farad

wn = 1 / sqrt(L * C);
zeta = (R / 2) * sqrt(C / L);
overshoot_pct = 100 * exp(-pi * zeta / sqrt(1 - zeta^2));
settling_2pct = 4 / (zeta * wn);

fprintf('wn = %.2f rad/s | zeta = %.3f | overshoot = %.2f%% | Ts(2%%) = %.4f s\n', ...
    wn, zeta, overshoot_pct, settling_2pct);

f = logspace(0, 5, 400);
w = 2 * pi * f;
s = 1j * w;
H = 1 ./ (L * C * s.^2 + R * C * s + 1);
mag_db = 20 * log10(abs(H));
phase_deg = angle(H) * (180 / pi);

figure;
subplot(2,1,1); semilogx(f, mag_db, 'LineWidth', 1.5); grid on;
ylabel('Magnitude (dB)'); title('Series RLC Bode Response');
subplot(2,1,2); semilogx(f, phase_deg, 'LineWidth', 1.5); grid on;
ylabel('Phase (deg)'); xlabel('Frequency (Hz)');
