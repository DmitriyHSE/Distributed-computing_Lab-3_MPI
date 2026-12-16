"""Repeated end-to-end MPI/pthreads benchmarks on identical inputs."""
import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from generate_bodies import generate
from test import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('--pthread-exe')
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--sizes', nargs='+', type=int, default=[256, 1024, 4096, 10000])
    parser.add_argument('--workers', nargs='+', type=int, default=[1, 2, 4, 8, 12])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--results', default='Results and visualization')
    options = parser.parse_args()
    if min(options.sizes + options.workers + [options.repeats, options.steps]) < 1 or 1 not in options.workers:
        parser.error('positive values required; workers must include 1')
    executables = {'mpi': str(Path(options.exe).resolve())}
    if options.pthread_exe:
        executables['pthread'] = str(Path(options.pthread_exe).resolve())
    launcher = shutil.which(options.mpiexec)
    if not launcher:
        parser.error('mpiexec not found')
    destination = Path(options.results).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    metadata = dict(platform=platform.platform(), processor=platform.processor(),
                    options=vars(options), launcher=launcher,
                    executable_sha256={kind: hashlib.sha256(Path(exe).read_bytes()).hexdigest()
                                       for kind, exe in executables.items()},
                    clock='perf_counter; full subprocess including CSV; one warmup per configuration')
    (destination / 'benchmark_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    fields = ['kind', 'n', 'workers', 'repeat', 'warmup', 'seconds']
    with (destination / 'timings_raw.csv').open('w', newline='') as output, tempfile.TemporaryDirectory() as temporary:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        folder = Path(temporary)
        for n in options.sizes:
            data = folder / 'bodies.txt'
            generate(n, data, 42)
            baseline = None
            configurations = [(kind, workers) for kind in executables for workers in options.workers]
            for repetition in range(options.repeats + 1):
                order = configurations.copy()
                random.Random(42 + n + repetition).shuffle(order)
                for kind, workers in order:
                    command = [executables[kind], str(data), str(options.steps * 3600)]
                    if kind == 'mpi':
                        command = [launcher, '-n', str(workers)] + command
                    else:
                        command.append(str(workers))
                    start = time.perf_counter()
                    result = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=300)
                    elapsed = time.perf_counter() - start
                    if result.returncode:
                        raise RuntimeError(f'{command}\n{result.stdout}\n{result.stderr}')
                    with (folder / 'output_coordinates.csv').open() as stream:
                        rows = [[float(value) for value in row] for row in csv.reader(stream, delimiter=';')]
                    assert len(rows) == options.steps + 1 and rows[-1][0] == options.steps * 3600
                    assert all(len(row) == 2 * n + 1 for row in rows)
                    if baseline is None:
                        baseline = rows
                    compare(rows, baseline)
                    writer.writerow(dict(kind=kind, n=n, workers=workers, repeat=repetition,
                                         warmup=int(repetition == 0), seconds=elapsed))
                    output.flush()
                print(f'N={n}, round={repetition}/{options.repeats}: all trajectories agree', flush=True)
    print(destination)


if __name__ == '__main__':
    main()
