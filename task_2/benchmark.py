"""Run verified MPI benchmarks and write the measurements and figures."""

import argparse
import csv
from itertools import chain
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from typing import NamedTuple


class Sample(NamedTuple):
    size: int
    padded_size: int
    processes: int
    repeat: int
    seconds: float


class Summary(NamedTuple):
    size: int
    padded_size: int
    processes: int
    repeats: int
    median_seconds: float
    min_seconds: float
    max_seconds: float
    speedup: float
    efficiency: float


def run_case(launcher, executable, size, processes, repeats):
    print(f"N={size}, P={processes}, repeats={repeats}", flush=True)
    command = [*launcher, "-n", str(processes), str(executable),
               str(size), str(repeats), "--check"]
    completed = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if completed.returncode:
        raise RuntimeError(f"MPI run failed (N={size}, P={processes}):\n"
                           f"{completed.stdout}{completed.stderr}")

    reader = csv.DictReader(completed.stdout.splitlines())
    if reader.fieldnames != list(Sample._fields):
        raise RuntimeError(f"Unexpected MPI output:\n{completed.stdout}")
    samples = [Sample(int(row["size"]), int(row["padded_size"]), int(row["processes"]),
                      int(row["repeat"]), float(row["seconds"])) for row in reader]
    side = math.isqrt(processes)
    padded_size = ((size + side - 1) // side) * side
    expected = [(size, padded_size, processes, r) for r in range(1, repeats + 1)]
    if [sample[:4] for sample in samples] != expected:
        raise RuntimeError(f"Incorrect sample metadata (N={size}, P={processes}).")
    if any(not math.isfinite(s.seconds) or s.seconds <= 0 for s in samples):
        raise RuntimeError(f"Invalid time measurement (N={size}, P={processes}).")
    return samples


def summarize(cases):
    medians = {key: statistics.median(s.seconds for s in samples)
               for key, samples in cases.items()}
    rows = []
    for (size, processes), samples in cases.items():
        times = [sample.seconds for sample in samples]
        median = medians[size, processes]
        speedup = medians[size, 1] / median
        rows.append(Summary(size, samples[0].padded_size, processes, len(samples),
                            median, min(times), max(times), speedup, speedup / processes))
    return rows


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def plot_results(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    sizes = sorted({row.size for row in rows})
    x_padding = max((sizes[-1] / sizes[0]) ** 0.05, 1.04)
    process_counts = sorted({row.processes for row in rows})
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": "#172435", "axes.labelcolor": "#172435",
        "xtick.color": "#334155", "ytick.color": "#334155",
        "axes.edgecolor": "#a9b7c7",
        "axes.prop_cycle": plt.cycler(color=["#53677d", "#007c83", "#a44715", "#5545a2"]),
    })

    def make_figure(y_label):
        figure, axes = plt.subplots(figsize=(8.0, 4.25), layout="constrained")
        axes.set(xlabel="Размер стороны матрицы, N", ylabel=y_label, xscale="log")
        axes.spines[["top", "right"]].set_visible(False)
        axes.grid(axis="y", color="#d9e2eb", linewidth=0.8)
        axes.set_axisbelow(True)
        return figure, axes

    def decimal_tick(value, _):
        return f"{value:g}".replace(".", ",")

    time_fig, time_ax = make_figure("Время, с")
    time_ax.set_yscale("log")
    time_ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))
    speed_fig, speed_ax = make_figure("Ускорение, T₁ / Tₚ")
    speed_ax.yaxis.set_major_formatter(FuncFormatter(decimal_tick))

    for processes in process_counts:
        series = [row for row in rows if row.processes == processes]
        medians = [row.median_seconds for row in series]
        ranges = ([row.median_seconds - row.min_seconds for row in series],
                  [row.max_seconds - row.median_seconds for row in series])
        label = f"P = {processes}"
        time_ax.errorbar(sizes, medians, yerr=ranges, marker="o", markersize=5,
                         linewidth=1.8, elinewidth=1, capsize=3, label=label)
        speed_ax.plot(sizes, [row.speedup for row in series],
                      linestyle="--" if processes == 1 else "-",
                      marker=None if processes == 1 else "o", markersize=5,
                      linewidth=1.8, label=label)

    for figure, axes, filename in [(time_fig, time_ax, "time.png"),
                                   (speed_fig, speed_ax, "speedup.png")]:
        axes.set_xticks(sizes, labels=[str(size) for size in sizes])
        axes.set_xlim(sizes[0] / x_padding, sizes[-1] * x_padding)
        axes.xaxis.set_minor_locator(NullLocator())
        axes.legend(loc="upper left", frameon=False)
        figure.savefig(output / filename, dpi=170)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--launcher-arg", action="append", default=[],
                        help="argument passed to mpiexec before -n, repeatable")
    parser.add_argument("--sizes", type=int, nargs="+", default=[192, 384, 768, 1152, 1536, 2304])
    parser.add_argument("--processes", type=int, nargs="+", default=[1, 4, 9])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()

    executable = args.executable.resolve()
    if not executable.is_file():
        parser.error(f"executable does not exist: {executable}")
    if min(args.sizes) < 1 or args.repeats < 1:
        parser.error("sizes and repeats must be positive")
    if 1 not in args.processes or any(p < 1 or math.isqrt(p) ** 2 != p for p in args.processes):
        parser.error("process counts must be perfect squares and include 1")

    launcher = [args.mpiexec, *args.launcher_arg]
    cases = {}
    for size in sorted(set(args.sizes)):
        for processes in sorted(set(args.processes)):
            cases[size, processes] = run_case(launcher, executable, size, processes, args.repeats)

    summary = summarize(cases)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as config_dir:
        os.environ["MPLCONFIGDIR"] = config_dir
        plot_results(summary, output)
    write_csv(output / "measurements.csv", Sample._fields, chain.from_iterable(cases.values()))
    write_csv(output / "summary.csv", Summary._fields, summary)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
