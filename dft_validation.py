"""
dft_validation.py -- Simplified Direct DFT Validation Suite (Person 3)

Validates the nested-loop Direct DFT (`direct_dft`) in `signal_analysis.py`
against `np.fft.fft` across three focused experiment groups:
  Group A: Mathematical correctness on short test signals.
  Group B: Spectral characteristics (bins, resolution, leakage, windows).
  Group C: Acoustic Messenger FSK spectral analysis (1000 Hz and 2000 Hz).

Saves CSV tables and labelled PNG figures under `results/dft_evaluation/`.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import signal_analysis as sa


OUT_DIR = Path("results") / "dft_evaluation"
PLOTS_DIR = OUT_DIR / "plots"
SEED = 42


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _wrapped_phase_diff_deg(a_deg, b_deg):
    """Smallest signed angular difference (a_deg - b_deg) wrapped to [-180, 180]."""
    return ((a_deg - b_deg + 180.0) % 360.0) - 180.0


# ============================================================================
# Group A: Mathematical Correctness
# ============================================================================

def run_group_a():
    print("\n" + "=" * 72)
    print("GROUP A: Mathematical Correctness (direct_dft vs np.fft.fft)")
    print("-" * 72)

    fs = 8000.0
    t80 = np.arange(80) / fs
    t85 = np.arange(85) / fs

    cases = [
        ("impulse_N8", fs, np.array([1.0] + [0.0] * 7), None, None),
        ("constant_N16", fs, np.ones(16) * 0.5, 0.0, 0.5),
        ("single_tone_1000Hz", fs, 0.8 * np.sin(2 * np.pi * 1000.0 * t80), 1000.0, 0.8),
        ("two_tone_1000_1500Hz", fs,
         0.6 * np.sin(2 * np.pi * 1000.0 * t80) + 1.2 * np.sin(2 * np.pi * 1500.0 * t80 + np.pi / 4.0),
         1500.0, 1.2),
        ("odd_length_1600Hz_N85", fs, 0.9 * np.sin(2 * np.pi * 1600.0 * t85), 1600.0, 0.9),
    ]

    rows = []
    demo_freqs = demo_dft_mag = demo_fft_mag = demo_dft_phase = demo_fft_phase = None

    for name, case_fs, sig, true_f, true_amp in cases:
        X_dft = sa.direct_dft(sig)
        X_fft = np.fft.fft(sig)

        diff = np.abs(X_dft - X_fft)
        max_abs_err = float(np.max(diff))
        mean_abs_err = float(np.mean(diff))
        rel_l2_err = float(np.linalg.norm(X_dft - X_fft) / max(float(np.linalg.norm(X_fft)), 1e-18))

        # Rectangular window one-sided spectrum & active-bin phase comparison
        freqs, mag_dft, X_spec_dft = sa.compute_spectrum(sig, case_fs, window="rect", method="dft")
        _, mag_fft, X_spec_fft = sa.compute_spectrum(sig, case_fs, window="rect", method="fft")

        half = len(freqs)
        active_mask = np.abs(X_spec_fft[:half]) > 1e-6
        phase_dft = np.angle(X_spec_dft[:half], deg=True)
        phase_fft = np.angle(X_spec_fft[:half], deg=True)
        if np.any(active_mask):
            max_phase_err = float(np.max(np.abs(_wrapped_phase_diff_deg(phase_dft[active_mask], phase_fft[active_mask]))))
        else:
            max_phase_err = 0.0

        if true_f is not None and true_f > 0:
            det_f_dft = sa.detect_frequency(sig, case_fs, window="rect", method="dft")
            det_f_fft = sa.detect_frequency(sig, case_fs, window="rect", method="fft")
            freq_err = abs(det_f_dft - true_f)
            idx_pk = int(np.argmin(np.abs(freqs - true_f)))
            amp_dft = float(mag_dft[idx_pk])
            amp_fft = float(mag_fft[idx_pk])
            amp_err = abs(amp_dft - true_amp)
        elif true_f == 0.0:
            det_f_dft = det_f_fft = 0.0
            freq_err = 0.0
            amp_dft = float(mag_dft[0])
            amp_fft = float(mag_fft[0])
            amp_err = abs(amp_dft - true_amp)
        else:
            det_f_dft = det_f_fft = freq_err = ""
            amp_dft = amp_fft = amp_err = ""

        if name == "two_tone_1000_1500Hz":
            demo_freqs = freqs
            demo_dft_mag = mag_dft
            demo_fft_mag = mag_fft
            demo_dft_phase = phase_dft
            demo_fft_phase = phase_fft

        rows.append({
            "case": name,
            "N": len(sig),
            "fs_hz": case_fs,
            "max_abs_err": f"{max_abs_err:.3e}",
            "mean_abs_err": f"{mean_abs_err:.3e}",
            "rel_l2_err": f"{rel_l2_err:.3e}",
            "true_freq_hz": true_f if true_f is not None else "",
            "dft_freq_hz": det_f_dft,
            "fft_freq_hz": det_f_fft,
            "freq_err_hz": f"{freq_err:.4f}" if freq_err != "" else "",
            "true_amp": true_amp if true_amp is not None else "",
            "dft_amp": f"{amp_dft:.6f}" if amp_dft != "" else "",
            "fft_amp": f"{amp_fft:.6f}" if amp_fft != "" else "",
            "amp_err": f"{amp_err:.6f}" if amp_err != "" else "",
            "max_phase_err_deg": f"{max_phase_err:.3e}",
        })
        print(f"  {name:<22} N={len(sig):<3} | max_err={max_abs_err:.3e} rel_L2={rel_l2_err:.3e} phase_err={max_phase_err:.3e} deg")

    save_csv(OUT_DIR / "math_correctness.csv", rows)

    # Plot Group A (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    names = [r["case"] for r in rows]
    x_pos = np.arange(len(names))
    max_errs = [max(float(r["max_abs_err"]), 1e-17) for r in rows]
    mean_errs = [max(float(r["mean_abs_err"]), 1e-17) for r in rows]

    axes[0].bar(x_pos - 0.18, max_errs, width=0.36, label="Max Absolute Error")
    axes[0].bar(x_pos + 0.18, mean_errs, width=0.36, label="Mean Absolute Error")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("Absolute Complex Error")
    axes[0].set_title("A1. Numerical Error vs np.fft.fft")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].stem(demo_freqs, demo_fft_mag, linefmt="C1-", markerfmt="C1o", basefmt=" ", label="NumPy FFT")
    axes[1].stem(demo_freqs, demo_dft_mag, linefmt="C0--", markerfmt="C0x", basefmt=" ", label="Direct DFT")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("One-Sided Amplitude")
    axes[1].set_title("A2. Magnitude Overlay (1000 Hz + 1500 Hz)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    active = demo_fft_mag > 1e-6
    axes[2].stem(demo_freqs[active], demo_fft_phase[active], linefmt="C1-", markerfmt="C1o", basefmt=" ", label="NumPy FFT")
    axes[2].stem(demo_freqs[active], demo_dft_phase[active], linefmt="C0--", markerfmt="C0x", basefmt=" ", label="Direct DFT")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Phase (degrees)")
    axes[2].set_title("A3. Phase on Active Bins (|X| > 1e-6)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Group A: Direct DFT Mathematical Correctness vs NumPy FFT", fontsize=13, fontweight="bold")
    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / "math_correctness.png", dpi=140)
    plt.close(fig)
    return rows


# ============================================================================
# Group B: Spectral Characteristics
# ============================================================================

def run_group_b():
    print("\n" + "=" * 72)
    print("GROUP B: Spectral Characteristics (Leakage, Windows, Resolution)")
    print("-" * 72)

    fs = 8000.0
    N = 160  # df = 50 Hz
    df = fs / N
    t = np.arange(N) / fs

    offsets = [0.0, 0.25, 0.5]
    rows = []

    demo_freqs = demo_on_rect = demo_off_rect = demo_off_hann = None

    # B1. Rectangular vs Hann window across on-bin and off-bin frequencies
    for win_name in ("rect", "hann"):
        for frac in offsets:
            f_test = 1000.0 + frac * df
            sig = np.sin(2 * np.pi * f_test * t)
            freqs, mag_dft, _ = sa.compute_spectrum(sig, fs, window=win_name, method="dft")
            det_f = sa.detect_frequency(sig, fs, window=win_name, method="dft")

            pwr = mag_dft ** 2
            total_pwr = float(np.sum(pwr[1:]))
            idx_nearest = int(np.argmin(np.abs(freqs - f_test)))

            outside = np.ones(len(pwr), dtype=bool)
            outside[0] = False
            outside[max(1, idx_nearest - 2):min(len(pwr), idx_nearest + 3)] = False
            leakage_pct = 100.0 * float(np.sum(pwr[outside]) / max(total_pwr, 1e-18))

            rows.append({
                "experiment": "window_and_leakage",
                "window": win_name,
                "N": N,
                "fs_hz": fs,
                "df_hz": df,
                "bin_offset": frac,
                "true_freq_hz": f_test,
                "detected_freq_hz": det_f,
                "freq_err_hz": f"{abs(det_f - f_test):.2f}",
                "peak_amp": f"{float(mag_dft[idx_nearest]):.6f}",
                "leakage_outside_pct": f"{leakage_pct:.4f}",
            })
            print(f"  B1 win={win_name:<4} offset={frac:.2f} | det_f={det_f:>6.1f} Hz err={abs(det_f - f_test):>5.2f} Hz leak={leakage_pct:.4f}%")

            if frac == 0.0 and win_name == "rect":
                demo_freqs, demo_on_rect = freqs, mag_dft
            elif frac == 0.5 and win_name == "rect":
                demo_off_rect = mag_dft
            elif frac == 0.5 and win_name == "hann":
                demo_off_hann = mag_dft

    # B2. Effect of signal length N on frequency resolution (1000 Hz + 1050 Hz, Hann)
    res_lengths = [80, 160, 320, 640]
    res_curves = []
    for N_res in res_lengths:
        df_r = fs / N_res
        t_r = np.arange(N_res) / fs
        sig_r = np.sin(2 * np.pi * 1000.0 * t_r) + np.sin(2 * np.pi * 1050.0 * t_r)
        freqs_r, mag_r, _ = sa.compute_spectrum(sig_r, fs, window="hann", method="dft")
        det_f_r = sa.detect_frequency(sig_r, fs, window="hann", method="dft")
        res_curves.append((N_res, df_r, freqs_r, mag_r))

        rows.append({
            "experiment": "frequency_resolution",
            "window": "hann",
            "N": N_res,
            "fs_hz": fs,
            "df_hz": df_r,
            "bin_offset": "",
            "true_freq_hz": "1000+1050",
            "detected_freq_hz": det_f_r,
            "freq_err_hz": "",
            "peak_amp": f"{float(np.max(mag_r[1:])):.6f}",
            "leakage_outside_pct": "",
        })
        print(f"  B2 N={N_res:<3} df={df_r:>5.1f} Hz | peak_detected={det_f_r:.1f} Hz")

    save_csv(OUT_DIR / "spectral_characteristics.csv", rows)

    # Plot Group B (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    zoom = (demo_freqs >= 600) & (demo_freqs <= 1400)
    axes[0].plot(demo_freqs[zoom], 20 * np.log10(np.maximum(demo_on_rect[zoom], 1e-12)),
                 "o-", markersize=4, label="Rect (on-bin 1000 Hz)")
    axes[0].plot(demo_freqs[zoom], 20 * np.log10(np.maximum(demo_off_rect[zoom], 1e-12)),
                 "s--", markersize=4, label="Rect (off-bin 1025 Hz)")
    axes[0].plot(demo_freqs[zoom], 20 * np.log10(np.maximum(demo_off_hann[zoom], 1e-12)),
                 "^-", markersize=4, label="Hann (off-bin 1025 Hz)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].set_title("B1. Spectral Leakage: Rect vs Hann")
    axes[0].set_ylim(-90, 5)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    for win_name, style in (("rect", "o-"), ("hann", "s-")):
        sub = [r for r in rows if r["experiment"] == "window_and_leakage" and r["window"] == win_name]
        axes[1].plot(
            [r["bin_offset"] for r in sub],
            [float(r["leakage_outside_pct"]) for r in sub],
            style,
            label=f"{win_name} window",
        )
    axes[1].set_xlabel("Fractional Bin Offset (bins)")
    axes[1].set_ylabel("Energy Outside +-2 Bins (%)")
    axes[1].set_title("B2. Leakage Energy vs Bin Offset")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    for N_res, df_r, f_r, m_r in res_curves:
        z = (f_r >= 850) & (f_r <= 1200)
        axes[2].plot(f_r[z], m_r[z], ".-", label=f"N={N_res} (df={df_r:.1f} Hz)")
    axes[2].axvline(1000.0, color="gray", linestyle="--", linewidth=0.8)
    axes[2].axvline(1050.0, color="gray", linestyle="--", linewidth=0.8)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("One-Sided Amplitude")
    axes[2].set_title("B3. Signal Length N vs Resolution (1000+1050 Hz)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Group B: Spectral Characteristics (Leakage, Windows, Frequency Resolution)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "spectral_characteristics.png", dpi=140)
    plt.close(fig)
    return rows


# ============================================================================
# Group C: FSK Signal Analysis (Acoustic Messenger: 1000 Hz & 2000 Hz)
# ============================================================================

def run_group_c():
    print("\n" + "=" * 72)
    print("GROUP C: Acoustic Messenger FSK Signal Analysis (1000 Hz & 2000 Hz)")
    print("-" * 72)

    fs = 8000.0
    f0, f1 = 1000.0, 2000.0
    rng = np.random.default_rng(SEED)

    N_nom = 160  # 20 ms, df = 50 Hz
    t_nom = np.arange(N_nom) / fs
    sig_bit0 = np.sin(2 * np.pi * f0 * t_nom)
    sig_bit1 = np.sin(2 * np.pi * f1 * t_nom)
    sig_both = 0.8 * np.sin(2 * np.pi * f0 * t_nom) + 0.8 * np.sin(2 * np.pi * f1 * t_nom)

    N_short = 16  # 2 ms, df = 500 Hz
    t_short = np.arange(N_short) / fs
    sig_short = 0.8 * np.sin(2 * np.pi * f0 * t_short) + 0.8 * np.sin(2 * np.pi * f1 * t_short)

    sig_noisy = sig_both + rng.normal(0.0, 0.8, N_nom)

    fsk_cases = [
        ("bit_0_1000Hz", sig_bit0),
        ("bit_1_2000Hz", sig_bit1),
        ("both_1000_2000Hz", sig_both),
        ("short_window_N16", sig_short),
        ("noisy_both_sigma0.8", sig_noisy),
    ]

    rows = []
    spectra = {}
    for name, sig in fsk_cases:
        freqs, mag_dft, _ = sa.compute_spectrum(sig, fs, window="hann", method="dft")
        _, mag_fft, _ = sa.compute_spectrum(sig, fs, window="hann", method="fft")
        det_f = sa.detect_frequency(sig, fs, window="hann", method="dft")

        idx0 = int(np.argmin(np.abs(freqs - f0)))
        idx1 = int(np.argmin(np.abs(freqs - f1)))
        amp_1000 = float(mag_dft[idx0])
        amp_2000 = float(mag_dft[idx1])
        mid_bins = np.arange(idx0 + 1, idx1)
        mid_valley = float(np.min(mag_dft[mid_bins])) if len(mid_bins) > 0 else float(min(amp_1000, amp_2000))
        dft_vs_fft_diff = float(np.max(np.abs(mag_dft - mag_fft)))

        spectra[name] = (freqs, mag_dft, mag_fft)
        rows.append({
            "case": name,
            "N": len(sig),
            "fs_hz": fs,
            "df_hz": fs / len(sig),
            "detected_peak_hz": det_f,
            "amp_at_1000hz": f"{amp_1000:.6f}",
            "amp_at_2000hz": f"{amp_2000:.6f}",
            "mid_valley_amp": f"{mid_valley:.6f}",
            "dft_vs_fft_max_diff": f"{dft_vs_fft_diff:.3e}",
        })
        print(
            f"  {name:<20} N={len(sig):<3} | peak={det_f:>6.1f} Hz "
            f"A(1k)={amp_1000:.3f} A(2k)={amp_2000:.3f} valley={mid_valley:.4f} diff={dft_vs_fft_diff:.2e}"
        )

    save_csv(OUT_DIR / "fsk_signal_analysis.csv", rows)

    # Plot Group C (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    f_0, m_0, _ = spectra["bit_0_1000Hz"]
    f_1, m_1, _ = spectra["bit_1_2000Hz"]
    axes[0].plot(f_0, m_0, label="Bit 0 (1000 Hz)")
    axes[0].plot(f_1, m_1, label="Bit 1 (2000 Hz)")
    axes[0].axvline(1000.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].axvline(2000.0, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_xlim(0, 3500)
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("One-Sided Amplitude")
    axes[0].set_title("C1. Single-Bit FSK Spectra (Direct DFT)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    f_b, m_b_dft, m_b_fft = spectra["both_1000_2000Hz"]
    axes[1].plot(f_b, m_b_fft, "C1-", linewidth=2.2, label="NumPy FFT")
    axes[1].plot(f_b, m_b_dft, "C0--", marker="o", markersize=2.5, label="Direct DFT")
    axes[1].axvline(1000.0, color="gray", linestyle=":", linewidth=0.9, label="f0 = 1000 Hz")
    axes[1].axvline(2000.0, color="black", linestyle=":", linewidth=0.9, label="f1 = 2000 Hz")
    axes[1].set_xlim(0, 3500)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("One-Sided Amplitude")
    axes[1].set_title("C2. Combined Signal (1000 Hz + 2000 Hz)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    f_s, m_s, _ = spectra["short_window_N16"]
    f_n, m_n, _ = spectra["noisy_both_sigma0.8"]
    axes[2].plot(f_b, m_b_dft, label="Clean (N=160, df=50 Hz)")
    axes[2].plot(f_s, m_s, "o-", markersize=3.5, label="Short window (N=16, df=500 Hz)")
    axes[2].plot(f_n, m_n, alpha=0.85, label="Noisy (N=160, sigma=0.8)")
    axes[2].axvline(1000.0, color="gray", linestyle="--", linewidth=0.8)
    axes[2].axvline(2000.0, color="gray", linestyle="--", linewidth=0.8)
    axes[2].set_xlim(0, 3500)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("One-Sided Amplitude")
    axes[2].set_title("C3. Effect of Short Window & Noise")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Group C: Acoustic Messenger FSK Signal Analysis (Direct DFT)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fsk_signal_analysis.png", dpi=140)
    plt.close(fig)
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    run_group_a()
    run_group_b()
    run_group_c()

    print("\n" + "=" * 72)
    print(f"Done. Saved CSVs and plots under: {OUT_DIR}")


if __name__ == "__main__":
    main()
