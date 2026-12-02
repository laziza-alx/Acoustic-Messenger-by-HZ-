"""Plot BER summaries from the existing Acoustic Messenger receiver's trials.csv.

Usage (from the project root):
    python plot_test.py
    python plot_test.py --csv results/trials.csv --output results/plots

Each graph puts every tested setting at an evenly spaced position (sorted),
so close values like 0.010, 0.011, 0.012 s do not pile up. For each setting it
shows every single trial (small dots), the min-max spread (grey bar), the mean
BER (big dot: green = reliable, red = not) and how many trials were run (n=).
"Reliable" means mean BER <= RELIABLE_BER (5%, i.e. at most 1 error in 32 bits).

When running receiver.py, set Trial note as one of:
    experiment=bit_duration; trial=1
    experiment=tone_separation; trial=1
    experiment=background_interference; setting=quiet; trial=1
    experiment=timing_offset; trial=1

The script reads receiver.py's CSV without changing it. It does NOT
simulate experiments, generate BER values, or impose a trial limit.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")  # Save PNGs without opening a graphical window.
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "results" / "trials.csv"
DEFAULT_OUTPUT = ROOT / "results" / "plots"

RELIABLE_BER = 0.05

# name: (x-axis label, numeric or category, does a bigger value mean easier decoding?)
EXPERIMENTS = {
    "bit_duration": ("Bit Duration (s)", "numeric", True),
    "tone_separation": ("Tone Separation |f1 - f0| (Hz)", "numeric", True),
    "background_interference": ("Background Interference", "category", False),
    "timing_offset": ("Timing Offset (ms)", "numeric", False),
}


def parse_note(note):
    """Return key=value labels separated by semicolons in Trial note."""
    return {
        key.strip().lower(): value.strip()
        for key, value in re.findall(r"(?:^|;)\s*([\w-]+)\s*=\s*([^;]+)", note or "")
    }


def get_ber(row):
    """Prefer exact errors/n_bits; receiver.py rounds its stored ber."""
    if row.get("errors") not in (None, "") and row.get("n_bits") not in (None, ""):
        errors = float(row["errors"])
        count = float(row["n_bits"])
        if count <= 0 or errors < 0 or errors > count:
            raise ValueError("Invalid errors or n_bits")
        return errors / count

    if row.get("ber") in (None, ""):
        raise ValueError("Missing errors/n_bits and ber")
    value = float(row["ber"])
    if not 0 <= value <= 1:
        raise ValueError("BER is outside 0..1")
    return value
def get_setting(row, experiment, labels):
    """Read measured settings from actual CSV columns, not from guessed notes."""
    if experiment == "bit_duration":
        return float(row["bit_duration_s"])
    if experiment == "tone_separation":
        return abs(float(row["f1_hz"]) - float(row["f0_hz"]))
    if experiment == "timing_offset":
        return float(row["offset_ms"])
    if experiment == "background_interference":
        setting = labels.get("setting", "").strip().lower()
        if not setting:
            raise ValueError("Background interference needs setting=quiet/talking/music in Trial note")
        return setting
    raise ValueError("Unsupported experiment")


def load_groups(csv_path):
    groups = {name: defaultdict(list) for name in EXPERIMENTS}
    ignored = []

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"note", "ber", "bit_duration_s", "f0_hz", "f1_hz", "offset_ms"}
        fields = set(reader.fieldnames or ())
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(missing)}")

        for line_number, row in enumerate(reader, start=2):
            labels = parse_note(row.get("note", ""))
            experiment = labels.get("experiment", "").lower()
            if experiment not in EXPERIMENTS:
                ignored.append((line_number, "Missing/unknown experiment label in Trial note"))
                continue
            try:
                setting = get_setting(row, experiment, labels)
                ber = get_ber(row)
            except (ValueError, KeyError, TypeError) as exc:
                ignored.append((line_number, str(exc)))
                continue
            groups[experiment][setting].append(ber)

    return groups, ignored


def reliable_from(keys, averages):
    """Smallest tested value from which every larger tested value is reliable."""
    start = None
    for key, avg in zip(reversed(keys), reversed(averages)):
        if avg > RELIABLE_BER:
            break
        start = key
    return start


def make_plot(experiment, settings, output_dir):
    xlabel, style, bigger_is_better = EXPERIMENTS[experiment]
    if not settings:
        print(f"SKIP {experiment}: no labelled valid trials")
        return

    if style == "numeric":
        keys = sorted(settings)
        labels = [f"{k:g}" for k in keys]
    else:
        preferred = ["quiet", "talking", "music"]
        keys = [k for k in preferred if k in settings]
        keys += sorted(k for k in settings if k not in keys)
        labels = [str(k).title() for k in keys]

    averages = [mean(settings[k]) for k in keys]
    lows = [min(settings[k]) for k in keys]
    highs = [max(settings[k]) for k in keys]
    counts = [len(settings[k]) for k in keys]
    colors = ["tab:green" if avg <= RELIABLE_BER else "tab:red" for avg in averages]
    x = list(range(len(keys)))

    fig, ax = plt.subplots(figsize=(9, 5))
    top = max(0.2, min(1.05, max(highs) + 0.15))

    if bigger_is_better and style == "numeric":
        start = reliable_from(keys, averages)
        if start is not None:
            i = keys.index(start)
            ax.axvspan(i - 0.5, len(keys) - 0.5, color="tab:green", alpha=0.08)
            ax.axvline(i - 0.5, color="tab:green", linestyle=":", linewidth=1.5)
            ax.text(i - 0.4, top * 0.93, f"reliable from {start:g}", color="tab:green",
                    fontsize=10, fontweight="bold", va="top")

    if style == "numeric":
        ax.plot(x, averages, "-", color="tab:blue", linewidth=2, zorder=2, label="mean BER")
    else:
        ax.bar(x, averages, width=0.5, color=colors, alpha=0.35, label="mean BER")
    ax.vlines(x, lows, highs, color="grey", linewidth=7, alpha=0.3, label="min-max of trials")
    trial_x = [xi for xi, k in zip(x, keys) for _ in settings[k]]
    trial_y = [ber for k in keys for ber in settings[k]]
    ax.scatter(trial_x, trial_y, s=18, color="black", alpha=0.6, zorder=3, label="single trial")
    ax.scatter(x, averages, s=80, color=colors, edgecolor="black", zorder=4)
    ax.axhline(RELIABLE_BER, color="tab:green", linestyle="--", linewidth=1,
               label=f"reliable limit (BER <= {RELIABLE_BER:.0%})")

    for xi, high, count in zip(x, highs, counts):
        ax.annotate(f"n={count}", (xi, high), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)

    ax.set_xticks(x, labels=labels)
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_ylim(-0.02, top)
    ax.set_title(experiment.replace("_", " ").title() + " vs BER")
    ax.set_xlabel(xlabel + ("   (tested values, evenly spaced)" if style == "numeric" else ""))
    ax.set_ylabel("Bit Error Rate (BER)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    output = output_dir / f"{experiment}_ber.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)

    print(f"SAVED {output}")
    for label, avg, low, high, count in zip(labels, averages, lows, highs, counts):
        print(f"  {label:>10}  trials={count:<3} mean BER={avg:.4f}  min={low:.4f}  max={high:.4f}")
    if bigger_is_better and style == "numeric":
        start = reliable_from(keys, averages)
        print(f"  Reliable (mean BER <= {RELIABLE_BER:.0%}) from: {'none' if start is None else f'{start:g}'}")


def main():
    parser = argparse.ArgumentParser(description="Plot Acoustic Messenger experiment BER")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="CSV created by receiver.py (default: results/trials.csv)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output folder for the graphs (default: results/plots)")
    args = parser.parse_args()

    if not args.csv.is_file():
        parser.error(f"File not found: {args.csv}. Run receiver.py first.")

    try:
        groups, ignored = load_groups(args.csv)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
        
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Reading: {args.csv}")
    for experiment, settings in groups.items():
        make_plot(experiment, settings, args.output)

    if ignored:
        print(f"\nIgnored {len(ignored)} row(s):")
        for number, reason in ignored[:15]:
            print(f"  CSV line {number}: {reason}")
        if len(ignored) > 15:
            print("  ...")
        print("Use Trial note: experiment=bit_duration; trial=1")
        print("For noise: experiment=background_interference; setting=quiet; trial=1")


if __name__ == "__main__":
    main()
