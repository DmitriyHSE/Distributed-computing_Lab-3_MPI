import argparse
import csv
import math
import subprocess
import tempfile
from pathlib import Path
from generate_bodies import generate


def run(exe, launcher, folder, data, duration, workers, success=True):
    command = [launcher, '-n', str(workers), str(exe), str(data), str(duration)]
    result = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=60)
    if (result.returncode == 0) != success:
        raise AssertionError(f'{command}\n{result.stdout}\n{result.stderr}')
    if not success:
        return None
    with (folder / 'output_coordinates.csv').open() as stream:
        rows = [[float(value) for value in row] for row in csv.reader(stream, delimiter=';')]
    assert rows and all(math.isfinite(value) for row in rows for value in row)
    return rows


def compare(actual, expected):
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected):
        assert len(left) == len(right)
        assert all(math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-3) for x, y in zip(left, right))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('--mpiexec', default='mpiexec')
    options = parser.parse_args()
    exe = Path(options.exe).resolve()
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        data = folder / 'bodies.txt'
        generate(37, data, 42)
        other = folder / 'same.txt'
        generate(37, other, 42)
        assert data.read_bytes() == other.read_bytes()
        baseline = run(exe, options.mpiexec, folder, data, 5400, 1)
        assert [row[0] for row in baseline] == [0, 3600, 5400]
        assert all(len(row) == 75 for row in baseline)
        for workers in (2, 4):
            compare(run(exe, options.mpiexec, folder, data, 5400, workers), baseline)
        assert len(run(exe, options.mpiexec, folder, data, 0, 4)) == 1
        data.write_text('2\n2 0 0 0 1 0 0\n3 2 0 0 0 0 0\n')
        pair = run(exe, options.mpiexec, folder, data, 7200, 4)
        compare([pair[1]], [[3600, 3600, 0, 2, 0]])
        gravitational_constant = 6.67430e-11
        expected = [7200, 7200 + gravitational_constant * 3 / 4 * 3600**2, 0,
                    2 - gravitational_constant * 2 / 4 * 3600**2, 0]
        compare([pair[2]], [expected])
        data.write_text('1\n2 1 2 0 3 4 0\n')
        compare([run(exe, options.mpiexec, folder, data, 5400, 4)[-1]],
                [[5400, 16201, 21602]])
        data.write_text('2\n1 0 0 0 0 0 0\n1 0 0 0 0 0 0\n')
        run(exe, options.mpiexec, folder, data, 3600, 4, False)
        data.write_text('invalid\n')
        run(exe, options.mpiexec, folder, data, 3600, 2, False)
        run(exe, options.mpiexec, folder, data, -1, 2, False)
    print('PASS: generator; MPI 1/2/4 agreement; CSV shape; partial/zero duration; two-step Euler; one body with 4 processes; collision; invalid input/time.')


if __name__ == '__main__':
    main()
