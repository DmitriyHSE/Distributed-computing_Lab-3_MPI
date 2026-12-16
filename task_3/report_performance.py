"""Rebuild averages, graphs and report from measured timings."""
import argparse
import csv
import shutil
import statistics
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(folder):
    folder = Path(folder)
    with (folder / 'timings_raw.csv').open() as stream:
        raw = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in raw:
        if int(row['warmup']) == 0:
            groups[row['kind'], int(row['n']), int(row['workers'])].append(float(row['seconds']))
    summary = []
    for (kind, n, workers), times in sorted(groups.items()):
        mean = statistics.mean(times)
        speedup = statistics.mean(groups[kind, n, 1]) / mean
        summary.append(dict(kind=kind, n=n, workers=workers, repeats=len(times),
                            mean_seconds=mean, stdev_seconds=statistics.stdev(times) if len(times)>1 else 0,
                            min_seconds=min(times), max_seconds=max(times),
                            speedup=speedup, efficiency=speedup/workers))
    with (folder / 'performance_mean.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    shutil.copyfile(folder / 'performance_mean.csv', folder / 'timings_summary.csv')
    for metric, label in [('mean_seconds', 'Mean wall time [s]'), ('speedup', 'Speedup T1 / Tp'),
                          ('efficiency', 'Efficiency [%]')]:
        figure, axes = plt.subplots(figsize=(10, 6), layout='constrained')
        for kind, n in sorted({(row['kind'], row['n']) for row in summary}):
            rows = [row for row in summary if (row['kind'], row['n']) == (kind, n)]
            x = [row['workers'] for row in rows]
            y = [row[metric] * (100 if metric == 'efficiency' else 1) for row in rows]
            if metric == 'mean_seconds':
                axes.errorbar(x, y, yerr=[row['stdev_seconds'] for row in rows],
                              fmt='o-' if kind == 'mpi' else 's--', capsize=3, label=f'{kind}, N={n}')
            else:
                axes.plot(x, y, 'o-' if kind == 'mpi' else 's--', label=f'{kind}, N={n}')
        axes.set(xlabel='MPI processes / pthread workers', ylabel=label)
        axes.set_xticks(sorted({row['workers'] for row in summary}))
        if metric == 'mean_seconds':
            axes.set_yscale('log')
        axes.grid(alpha=.25)
        axes.legend(fontsize=8, ncol=2)
        for extension in ('png', 'svg'):
            name = {'mean_seconds': 'time_mean', 'speedup': 'speedup_mean', 'efficiency': 'efficiency_mean'}[metric]
            figure.savefig(folder / f'{name}.{extension}', dpi=160)
        plt.close(figure)
    text = '''# Результаты MPI и pthreads

Свежие измерения полного времени запуска получены через Python perf_counter вокруг subprocess.run. Время включает mpiexec для MPI, создание процессов или потоков, чтение, вычисления, обмены и запись CSV. Разбор CSV и проверка результата выполняются после остановки таймера. Сборка обеих программ выполнена GCC с -O2. Параметры машины и запуска сохранены в benchmark_metadata.json.

Входы созданы generate_bodies.py с seed=42. На каждой конфигурации выполнен один прогрев, исключённый из статистики, затем повторные измерения. Порядок конфигураций перемешивается воспроизводимо на каждом раунде. Исходные значения, включая прогревы, сохранены в timings_raw.csv. На всех запусках проверено совпадение всех координат с первой успешной конфигурацией для данного N, rel_tol=1e-11 и abs_tol=1e-3 м, а также число строк, столбцов и конечное время.

T_p — арифметическое среднее. S_p = T_1 / T_p. E_p = S_p / p. Для каждого N и каждой реализации своя база с p=1. p для MPI включает root, участвующий в расчётах. p для pthreads означает рабочие потоки, дополнительно есть главный поток. Поэтому равное p соответствует разной организации программы. Погрешности на графике времени показывают выборочное стандартное отклонение.

| Реализация | N | p | Повторы | Среднее, с | Ст. откл., с | Ускорение | Эффективность |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
    for row in summary:
        text += f"| {row['kind']} | {row['n']} | {row['workers']} | {row['repeats']} | {row['mean_seconds']:.6f} | {row['stdev_seconds']:.6f} | {row['speedup']:.3f} | {100*row['efficiency']:.1f}% |\n"
    text += '\n## Интерпретация\n\n'
    for n in sorted({row['n'] for row in summary}):
        best = {}
        for kind in sorted({row['kind'] for row in summary}):
            rows = [row for row in summary if row['n'] == n and row['kind'] == kind]
            winner = min(rows, key=lambda row: row['mean_seconds'])
            best[kind] = winner
            text += f"При N={n} минимальное среднее для {kind} получено при p={winner['workers']}, {winner['mean_seconds']:.4f} с, ускорение {winner['speedup']:.2f}.\n\n"
        if len(best) == 2:
            ratio = best['mpi']['mean_seconds'] / best['pthread']['mean_seconds']
            text += f'Отношение лучших средних MPI/pthreads для N={n} равно {ratio:.2f}. Значение больше единицы означает меньшее время pthreads.\n\n'
    text += '''На малых N затраты запуска и коммуникаций могут преобладать над вычислениями. Рост числа процессов поэтому не гарантирует ускорения. При увеличении N растёт доля попарного расчёта O(N²). MPI выполняет Allreduce на каждом шаге и обновляет полную копию тел в каждом процессе. В pthreads используется общая память, частные силы суммирует главный поток. Это объяснение возможных причин, отдельное профилирование не выполнялось.

Сравнение относится к этим двум реализациям на одной машине с включённым CSV, а не к MPI и pthreads вообще. Небольшое число повторов и фоновая нагрузка ограничивают точность выводов. Старые результаты pthreads не смешивались с новыми измерениями.
'''
    (folder / 'PERFORMANCE.md').write_text(text, encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='Results and visualization')
    report(parser.parse_args().results)

