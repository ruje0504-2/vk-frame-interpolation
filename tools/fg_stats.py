"""Summarize one or more runs of the same bench-fg A/B configuration."""
import argparse
import collections
import csv
import math
import random
import statistics


def quantile(values, p):
    return sorted(values)[math.ceil(p*len(values))-1]


def summary(values):
    return ' '.join(f'{v:.3f}' for v in (statistics.mean(values), quantile(values, .5),
                                        quantile(values, .95), quantile(values, .99)))


def measured(label, pairs):
    a, b = zip(*pairs.values())
    # Resample whole rounds, keeping each A/B pair and the scene mix together.
    rounds = collections.defaultdict(lambda: [0, 0])
    for key, pair in pairs.items():
        for i in (0, 1):
            rounds[key[:2]][i] += pair[i]
    rng = random.Random(61)
    totals = list(rounds.values())
    stats = []
    for _ in range(2000):
        x, y = zip(*rng.choices(totals, k=len(totals)))
        if sum(x):
            stats.append(100*(sum(y)/sum(x)-1))
    change = f'{100*(sum(b)/sum(a)-1):+.2f}%' if sum(a) else '-'
    ci = f'[{quantile(stats,.025):+.2f},{quantile(stats,.975):+.2f}]' if stats else '-'
    print(label, len(a), summary(a), summary(b), change, ci)


def analyze(files, exact):
    metrics = collections.defaultdict(dict)
    errors = collections.defaultdict(lambda: [[0, 0, 0], [0, 0, 0]])
    images = changed = peak = fields = field_delta = 0
    for run, name in enumerate(files):
        with open(name, newline='', encoding='utf-8') as stream:
            rounds = None
            frames = truth = times = 0
            for row in csv.reader(stream):
                if row[0] == '720p PERF A/B':
                    rounds = int(row[-1].split()[-1])
                elif row[0] == 'packed_luma_bytes':
                    print(name, *row)
                elif row[0] in ('ticks', 'time', 'stage'):
                    tag, hz, sc, r, t, b, cpu, duration = row
                    key = run, r, sc, t
                    times += tag != 'stage'
                    for metric, value in ((tag, duration), (tag+'-cpu', cpu)):
                        pair = metrics[metric+'-'+hz].setdefault(key, [None, None])
                        if pair[int(b)] is not None:
                            raise ValueError(f'duplicate timing {key}')
                        pair[int(b)] = float(value)
                elif row[0] == 'truth':
                    _, hz, sc, t, phase, b, absolute, square = row
                    truth += 1
                    for label in (hz, hz+'_'+phase, sc, 'all'):
                        sample = errors[label][int(b)]
                        sample[0] += int(absolute)
                        sample[1] += int(square)
                        sample[2] += 1280*720*3
                elif row[0] == 'diff':
                    frames += 1
                    images += 1
                    changed += int(row[-1]) != 0
                    peak = max(peak, int(row[-1]))
                elif row[0] == 'field':
                    fields += 1
                    field_delta += int(row[-2])
        if (rounds is None or frames < 60 or truth != 120 or
                (times != rounds*80 and not any(k.startswith('stage-') for k in metrics))):
            raise ValueError(f'incomplete run {name}')
    print('metric N A(mean p50 p95 p99) B(mean p50 p95 p99) delta% bootstrap95% (us)')
    for label, pairs in sorted(metrics.items()):
        measured(label, pairs)
    print('quality A(MAE PSNR) B(MAE PSNR) delta(MAE PSNR)')
    for label, sides in sorted(errors.items()):
        (ma, pa), (mb, pb) = [(e/n, 10*math.log10(n*65025/s) if s else math.inf)
                               for e, s, n in sides]
        print(f'{label} {ma:.6f} {pa:.6f} {mb:.6f} {pb:.6f} {mb-ma:+.6f} {pb-pa:+.6f}')
    print(f'RGBA differing frames {changed}/{images}, max delta {peak}, '
          f'changed field components {field_delta} over {fields} maps')
    if exact and (changed or field_delta):
        raise SystemExit('equivalence check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exact', action='store_true', help='require equal pixels and motion')
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args()
    analyze(args.runs, args.exact)
