"""
aggregate.py — combine per-seed results/*.json into a summary table.

Emits:
  docs/results/per_run.csv  — flat: one row per (model, dataset, seed, mode, height)
  docs/results/summary.csv  — one row per (model, dataset, mode, height) with mean+std
  docs/results/summary.json — same as summary.csv, JSON form

Per-height rows
---------------
SUES-200 drone images are split across 4 altitudes (150/200/250/300 m).
Methods whose test.py writes ``metrics.<dir>.by_height.<height>`` (currently
camp, dwdr, mccg, safe — others may follow) get one row per height in
addition to the existing pooled row.  The pooled row uses ``height=all``;
per-height rows use ``height=150`` etc.  Methods without per-height data only
emit the pooled ``height=all`` row.  University-1652 has no notion of height
and is always reported as ``height=all``.
"""
import os
import json
import glob
import argparse
import statistics


METRICS = ['r1', 'r5', 'r10', 'rt1', 'ap']
SUES200_HEIGHTS = ('150', '200', '250', '300')


def _mean_std(xs):
    if not xs:
        return (float('nan'), float('nan'))
    if len(xs) == 1:
        return (xs[0], 0.0)
    return (statistics.mean(xs), statistics.pstdev(xs))


def _has_all_metrics(d):
    """True if dict `d` has all five metric keys as numbers."""
    return isinstance(d, dict) and all(
        k in d and isinstance(d[k], (int, float)) for k in METRICS
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default='results')
    ap.add_argument('--out_dir',     default='docs/results')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── collect flat rows ────────────────────────────────────────────────────
    # One row per (model, dataset, seed, mode, height); height='all' = pooled.
    rows = []
    for p in sorted(glob.glob(os.path.join(args.results_dir, '*.json'))):
        with open(p) as f:
            r = json.load(f)
        model   = r.get('model')
        dataset = r.get('dataset')
        seed    = r.get('seed')
        for mode_tag, m in r.get('metrics', {}).items():
            # pooled (existing behaviour)
            if _has_all_metrics(m):
                rows.append({
                    'model':   model,
                    'dataset': dataset,
                    'seed':    seed,
                    'mode':    mode_tag,
                    'height':  'all',
                    **{k: m[k] for k in METRICS},
                })
            # per-height (SUES-200 only — driven by presence of by_height key)
            by_height = m.get('by_height') if isinstance(m, dict) else None
            if isinstance(by_height, dict):
                for h, hm in by_height.items():
                    if not _has_all_metrics(hm):
                        continue
                    rows.append({
                        'model':   model,
                        'dataset': dataset,
                        'seed':    seed,
                        'mode':    mode_tag,
                        'height':  str(h),
                        **{k: hm[k] for k in METRICS},
                    })

    # per_run.csv
    per_run = os.path.join(args.out_dir, 'per_run.csv')
    with open(per_run, 'w') as f:
        f.write('model,dataset,seed,mode,height,' + ','.join(METRICS) + '\n')
        for row in rows:
            f.write(
                f"{row['model']},{row['dataset']},{row['seed']},{row['mode']},{row['height']},"
                + ','.join(f"{row[k]:.2f}" for k in METRICS) + '\n'
            )
    print(f'[write] {per_run}  ({len(rows)} rows)')

    # ── aggregate by (model, dataset, mode, height) ──────────────────────────
    buckets = {}
    for row in rows:
        key = (row['model'], row['dataset'], row['mode'], row['height'])
        buckets.setdefault(key, []).append(row)

    summary_rows = []
    for (model, dataset, mode, height), items in sorted(buckets.items()):
        rec = {'model': model, 'dataset': dataset, 'mode': mode,
               'height': height, 'n_seeds': len(items)}
        for mk in METRICS:
            m, s = _mean_std([it[mk] for it in items])
            rec[f'{mk}_mean'] = m
            rec[f'{mk}_std']  = s
        summary_rows.append(rec)

    summary_csv = os.path.join(args.out_dir, 'summary.csv')
    hdr = ['model', 'dataset', 'mode', 'height', 'n_seeds']
    for mk in METRICS:
        hdr += [f'{mk}_mean', f'{mk}_std']
    with open(summary_csv, 'w') as f:
        f.write(','.join(hdr) + '\n')
        for r in summary_rows:
            f.write(','.join(str(r[k]) if isinstance(r[k], str) else
                             (f'{r[k]:.2f}' if isinstance(r[k], float) else str(r[k]))
                             for k in hdr) + '\n')
    print(f'[write] {summary_csv}  ({len(summary_rows)} rows)')

    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary_rows, f, indent=2)
    print(f'[write] {os.path.join(args.out_dir, "summary.json")}')


if __name__ == '__main__':
    main()
