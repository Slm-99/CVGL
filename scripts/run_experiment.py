"""
run_experiment.py — run a single (model, dataset, seed) experiment end-to-end:
  train → test (mode 1 sat→drone) → test (mode 2 drone→sat) → JSON metrics.

Example:
  python scripts/run_experiment.py --model lpn --dataset university --seed 42
  python scripts/run_experiment.py ... --epochs 2 --smoke

Outputs:
  logs/<name>.train.log
  logs/<name>.test_m1.log
  logs/<name>.test_m2.log
  results/<name>.json
  checkpoints/<name>/net_<last>.pth
"""
from __future__ import print_function, division

import os
import re
import sys
import json
import yaml
import argparse
import subprocess


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)


def _tee_run(cmd, log_path, env=None):
    """Run cmd, stream to stdout and log file, return (rc, full_stdout)."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    out_chunks = []
    with open(log_path, 'w') as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             env=env, bufsize=1, universal_newlines=True)
        for line in p.stdout:
            print(line, end='', flush=True)
            f.write(line)
            f.flush()
            out_chunks.append(line)
        rc = p.wait()
    return rc, ''.join(out_chunks)


# evaluate_gpu.py prints (order preserved):
#   Recall@1:xx.xx Recall@5:xx.xx Recall@10:xx.xx Recall@top1:xx.xx AP:xx.xx
METRIC_LINE = re.compile(
    r'Recall@1:\s*(?P<r1>[\d.]+)\s+'
    r'Recall@5:\s*(?P<r5>[\d.]+)\s+'
    r'Recall@10:\s*(?P<r10>[\d.]+)\s+'
    r'Recall@top1:\s*(?P<rt1>[\d.]+)\s+'
    r'AP:\s*(?P<ap>[\d.]+)'
)


def parse_metrics(text):
    m = None
    for line in text.splitlines()[::-1]:
        hit = METRIC_LINE.search(line)
        if hit:
            m = hit
            break
    if not m:
        return None
    return {k: float(v) for k, v in m.groupdict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model',    required=True)
    ap.add_argument('--dataset',  required=True, choices=['university', 'sues200'])
    ap.add_argument('--seed',     type=int, required=True)
    ap.add_argument('--epochs',   type=int, default=None,
                    help='Override epoch count (default: use config)')
    ap.add_argument('--batchsize', type=int, default=None)
    ap.add_argument('--data_root', default=os.environ.get('UAV_DATA_ROOT', './data'))
    ap.add_argument('--gpu',      default='0')
    ap.add_argument('--smoke',    action='store_true',
                    help='Short 2-epoch run for plumbing test')
    ap.add_argument('--skip_train', action='store_true')
    ap.add_argument('--skip_test',  action='store_true')
    args = ap.parse_args()

    cfg_path = f'configs/{args.model}_{args.dataset}.yaml'
    if not os.path.isfile(cfg_path):
        print(f'[error] missing config: {cfg_path}', file=sys.stderr)
        sys.exit(1)
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    name = f'{args.model}_{args.dataset}_seed{args.seed}'
    epochs = args.epochs if args.epochs is not None else \
             (2 if args.smoke else int(cfg.get('num_epochs', 120)))
    batchsize = args.batchsize or cfg.get('batchsize', 8)

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = args.gpu
    env['UAV_DATA_ROOT'] = os.path.abspath(args.data_root)
    env['PYTHONUNBUFFERED'] = '1'

    os.makedirs('logs', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    result_path = f'results/{name}.json'

    # On --skip_train, preserve non-metrics fields from a previous run so the
    # JSON keeps train_rc, errors, etc. (we're only re-running tests).
    result = {
        'model':     args.model,
        'dataset':   args.dataset,
        'seed':      args.seed,
        'epochs':    epochs,
        'name':      name,
        'cfg_path':  cfg_path,
        'data_root': env['UAV_DATA_ROOT'],
        'metrics':   {},
    }
    if args.skip_train and os.path.isfile(result_path):
        try:
            with open(result_path) as f:
                old = json.load(f)
            for k, v in old.items():
                if k != 'metrics':
                    result.setdefault(k, v)
        except Exception as e:
            print(f'[warn] could not reuse prior result {result_path}: {e}')

    # ── Train ────────────────────────────────────────────────────────────────
    if not args.skip_train:
        train_cmd = [
            sys.executable, 'train.py',
            '--config',     cfg_path,
            '--seed',       str(args.seed),
            '--name',       name,
            '--num_epochs', str(epochs),
            '--batchsize',  str(batchsize),
            '--gpu_ids',    args.gpu,
        ]
        # smoke: shorten warmup so we still hit training LR
        if args.smoke:
            train_cmd += ['--warm_epoch', '1', '--steps', '1']
        print(f'\n=== TRAIN: {" ".join(train_cmd)} ===')
        rc, _ = _tee_run(train_cmd, f'logs/{name}.train.log', env=env)
        if rc != 0:
            result['train_rc'] = rc
            with open(result_path, 'w') as f: json.dump(result, f, indent=2)
            sys.exit(rc)
        result['train_rc'] = 0

    # ── Test ─────────────────────────────────────────────────────────────────
    ckpt = f'checkpoints/{name}/net_{epochs - 1:03d}.pth'
    if not os.path.isfile(ckpt):
        # try non-padded fallback
        alt = f'checkpoints/{name}/net_{epochs - 1}.pth'
        ckpt = alt if os.path.isfile(alt) else ckpt

    test_dir_key = 'University-Release/test' if args.dataset == 'university' \
                   else 'SUES-200/test'
    test_dir = os.path.join(env['UAV_DATA_ROOT'], test_dir_key)

    if not args.skip_test:
        # Keep mode semantics aligned with the reference Safe-Net test.py:
        #   mode=1: query_satellite -> gallery_drone
        #   mode=2: query_drone -> gallery_satellite
        for mode, tag in [(1, 'sat2drone'), (2, 'drone2sat')]:
            # Wipe any stale per-height sidecar from a prior invocation so we
            # don't accidentally merge it as if it came from this test.
            sidecar = f'cache/per_height_mode{mode}.json'
            if os.path.exists(sidecar):
                os.remove(sidecar)

            test_cmd = [
                sys.executable, 'test.py',
                '--model',      args.model,
                '--dataset',    args.dataset,
                '--checkpoint', ckpt,
                '--test_dir',   test_dir,
                '--gpu_ids',    args.gpu,
                '--mode',       str(mode),
                '--batchsize',  '64',
                # Pass through img size so models trained at 384 (e.g. CAMP)
                # are evaluated at the same resolution.  Falls back to test.py's
                # 256 default when the config doesn't specify.
                '--h', str(cfg.get('h', 256)),
                '--w', str(cfg.get('w', 256)),
            ]
            print(f'\n=== TEST mode={mode} ({tag}) ===')
            rc, out = _tee_run(test_cmd, f'logs/{name}.test_m{mode}.log', env=env)
            if rc != 0:
                result.setdefault('errors', []).append(f'test_m{mode} rc={rc}')
                continue
            metrics = parse_metrics(out)
            if metrics:
                result['metrics'][tag] = metrics

            # SUES-200: merge per-height sidecar produced by test.py.
            if args.dataset == 'sues200' and os.path.isfile(sidecar):
                try:
                    with open(sidecar) as fh:
                        per_h = json.load(fh)
                    result['metrics'].setdefault(tag, {})['by_height'] = per_h
                except Exception as e:
                    print(f'[warn] failed to read {sidecar}: {e}')

    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'\n[result] saved {result_path}')
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
