% Hamming-Windowed Sinc FIR Low-Pass Filter & FFT Verification (MATLAB / Octave)

fs = 2000;
fc = 200;
N = 61;
n = (0:N-1) - (N-1)/2;

h = 2 * (fc / fs) * sinc(2 * (fc / fs) * n);
w = 0.54 - 0.46 * cos(2 * pi * (0:N-1) / (N-1)); % Hamming window
coeffs = (h .* w) / sum(h .* w);

t = 0:(1/fs):(1 - 1/fs);
sig = sin(2*pi*50*t) + sin(2*pi*600*t);
filtered = conv(sig, coeffs, 'same');

L = length(filtered);
Y = abs(fft(filtered)) / (L / 2);
f = (0:floor(L/2)) * (fs / L);

figure;
plot(f, Y(1:length(f)), 'LineWidth', 1.4); grid on;
xlim([0 800]); xlabel('Frequency (Hz)'); ylabel('Magnitude');
title('Filtered Spectrum (50 Hz Passband, 600 Hz Attenuated)');
