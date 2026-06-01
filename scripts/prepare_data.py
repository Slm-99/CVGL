"""
prepare_data.py — set up ./data/ to match config expectations.

Uses symlinks (no data duplication). Runs are safe to re-run.

University-1652:
  $UAV_DATA_ROOT/University-Release -> raw University1652 root
    (which must contain train/{satellite,drone} and test/*)

SUES-200 — two split modes:
  --official_split (recommended for paper comparison):
    Reads the fixed 120-class train list from sues200_official_indexs.yaml
    (verbatim copy of Reza-Zhu/SUES-200-Benchmark/script/indexs.yaml). The
    remaining 80 classes become the test set. This is the protocol the
    SUES-200 / SafeNet / etc papers use.

  Default (seed + train_ratio, NOT comparable to papers):
    Shuffles all 200 classes with a deterministic seed and takes the first
    train_ratio fraction as train. With the default 0.8 you get 160/40.
    Useful for ablations where you want a different split, but the test set
    will NOT match any published number.

Layout after either mode (test_n = 40 by default, 80 with --official_split):
  $UAV_DATA_ROOT/SUES-200/
    train/drone/<cls>/...
    train/satellite/<cls>/...
    test/query_drone/<cls>/...
    test/gallery_drone/<cls>/...
    test/query_satellite/<cls>/...
    test/gallery_satellite/<cls>/...

Usage:
  # Paper-comparable
  python scripts/prepare_data.py --official_split \
      --uav_root /mnt/my_disk/xiaomingDataset/UAV_Dataset --out ./data

  # Legacy seed-based (160/40)
  python scripts/prepare_data.py --seed 42 \
      --uav_root /mnt/my_disk/xiaomingDataset/UAV_Dataset --out ./data
"""
import os
import argparse
import random
import yaml


def _sym(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst) if os.path.islink(dst) else None
        if os.path.islink(dst):
            return
        if os.path.exists(dst):
            return
    os.symlink(src, dst)


def _symlink_dir(src, dst):
    """Symlink src (dir) to dst, replacing any existing symlink."""
    if os.path.islink(dst):
        os.unlink(dst)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(src, dst)


def setup_university(uav_root, out_root):
    src = os.path.join(uav_root, 'University1652')
    dst = os.path.join(out_root, 'University-Release')
    if not os.path.isdir(src):
        raise FileNotFoundError(f'University1652 not found at {src}')
    _symlink_dir(src, dst)
    print(f'[univ] {dst} -> {src}')


_OFFICIAL_INDEX_YAML = os.path.join(os.path.dirname(__file__),
                                    'sues200_official_indexs.yaml')


def _official_train_indices():
    """Return the 120 train class ids from the SUES-200 benchmark's indexs.yaml."""
    with open(_OFFICIAL_INDEX_YAML) as f:
        data = yaml.safe_load(f)
    idx = data['index']
    if len(idx) != 120:
        raise ValueError(f'expected 120 official train indices, got {len(idx)}')
    return idx


def setup_sues200(uav_root, out_root, train_ratio=0.8, seed=42,
                  official_split=False):
    src = os.path.join(uav_root, 'SUES200')
    drone_src = os.path.join(src, 'drone_view_512')
    sat_src   = os.path.join(src, 'satellite-view')
    if not (os.path.isdir(drone_src) and os.path.isdir(sat_src)):
        raise FileNotFoundError(f'SUES200 view folders missing under {src}')

    all_cls = sorted(d for d in os.listdir(drone_src)
                     if os.path.isdir(os.path.join(drone_src, d)))

    if official_split:
        train_set = set(_official_train_indices())
        missing = train_set - set(all_cls)
        if missing:
            raise FileNotFoundError(
                f'{len(missing)} official train classes not found on disk: '
                f'{sorted(missing)[:5]}...')
        train_cls = sorted(c for c in all_cls if c in train_set)
        test_cls  = sorted(c for c in all_cls if c not in train_set)
        print(f'[sues] official_split: total={len(all_cls)} '
              f'train={len(train_cls)} test={len(test_cls)}')
    else:
        rng = random.Random(seed)
        shuffled = all_cls.copy()
        rng.shuffle(shuffled)
        n_train = int(len(shuffled) * train_ratio)
        train_cls = sorted(shuffled[:n_train])
        test_cls  = sorted(shuffled[n_train:])
        print(f'[sues] seed_split(seed={seed}, ratio={train_ratio}): '
              f'total={len(all_cls)} train={len(train_cls)} test={len(test_cls)}')

    dst_root = os.path.join(out_root, 'SUES-200')

    # Wipe any prior train/ + test/ symlink trees so changing split mode (e.g.
    # seed-based -> official) doesn't leave behind stale class symlinks under
    # the wrong category. Underlying raw data is untouched (symlinks only).
    import shutil
    for sub in ('train', 'test'):
        d = os.path.join(dst_root, sub)
        if os.path.exists(d) or os.path.islink(d):
            shutil.rmtree(d, ignore_errors=True)

    # Train split
    for cls in train_cls:
        _symlink_dir(os.path.join(drone_src, cls),
                     os.path.join(dst_root, 'train', 'drone', cls))
        _symlink_dir(os.path.join(sat_src, cls),
                     os.path.join(dst_root, 'train', 'satellite', cls))

    # Test split
    for cls in test_cls:
        _symlink_dir(os.path.join(drone_src, cls),
                     os.path.join(dst_root, 'test', 'query_drone', cls))
        _symlink_dir(os.path.join(drone_src, cls),
                     os.path.join(dst_root, 'test', 'gallery_drone', cls))
        _symlink_dir(os.path.join(sat_src, cls),
                     os.path.join(dst_root, 'test', 'query_satellite', cls))
        _symlink_dir(os.path.join(sat_src, cls),
                     os.path.join(dst_root, 'test', 'gallery_satellite', cls))
    print(f'[sues] built {dst_root}/train and {dst_root}/test with symlinks')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--uav_root', default=os.environ.get(
        'UAV_RAW_ROOT', '/mnt/my_disk/xiaomingDataset/UAV_Dataset'),
        help='Directory holding raw University1652/, SUES200/')
    p.add_argument('--out',        default='./data',
                   help='Output symlink root (also the configs data_root)')
    p.add_argument('--train_ratio',    default=0.8, type=float,
                   help='Train fraction for seed-based split (ignored if --official_split)')
    p.add_argument('--seed',           default=42, type=int,
                   help='RNG seed for seed-based split (ignored if --official_split)')
    p.add_argument('--official_split', action='store_true',
                   help='Use the SUES-200 benchmark\'s fixed 120-train indexs.yaml '
                        '(required for paper-comparable numbers; see file docstring)')
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    setup_university(args.uav_root, args.out)
    setup_sues200(args.uav_root, args.out,
                  train_ratio=args.train_ratio, seed=args.seed,
                  official_split=args.official_split)
    print('done.')


if __name__ == '__main__':
    main()
