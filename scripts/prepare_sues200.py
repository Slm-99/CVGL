"""
prepare_sues200.py
------------------
Reorganises the raw SUES-200 dataset into the train/test split structure
expected by our dataloader.

Raw SUES-200 layout (what you have):
  SUES-200/
    drone_view_512/     (or drone_view/ or drone/)
      0001/ 0002/ ... 0200/
    satellite-view/     (or satellite_view/ or satellite/)
      0001/ 0002/ ... 0200/

Output layout (what we need):
  SUES-200/
    train/
      150/              # height placeholder (uses all drone images)
        drone/
          0001/ ... 0160/
        satellite/
          0001/ ... 0160/
    test/
      150/
        query_drone/
          0161/ ... 0200/
        gallery_satellite/
          0161/ ... 0200/
        gallery_drone/
          0161/ ... 0200/
        query_satellite/
          0161/ ... 0200/

Usage:
  python scripts/prepare_sues200.py --src ./data/SUES-200 --dst ./data/SUES-200

  # If your folder names are different:
  python scripts/prepare_sues200.py --src ./data/SUES-200 \
      --drone_dir drone_view_512 --satellite_dir satellite-view

  # Custom train/test split ratio (default 0.8 train):
  python scripts/prepare_sues200.py --src ./data/SUES-200 --train_ratio 0.8
"""

import os
import shutil
import argparse
import random


def find_view_dir(base, candidates):
    """Find the first existing candidate folder name."""
    for c in candidates:
        p = os.path.join(base, c)
        if os.path.isdir(p):
            return p
    return None


def copy_classes(class_ids, src_view_dir, dst_dir):
    """Copy class folders from src to dst."""
    os.makedirs(dst_dir, exist_ok=True)
    for cls in class_ids:
        src = os.path.join(src_view_dir, cls)
        dst = os.path.join(dst_dir, cls)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src',           default='./data/SUES-200',
                        help='Root of raw SUES-200 dataset')
    parser.add_argument('--dst',           default='./data/SUES-200',
                        help='Output root (can be same as src)')
    parser.add_argument('--drone_dir',     default='',
                        help='Drone folder name (auto-detected if empty)')
    parser.add_argument('--satellite_dir', default='',
                        help='Satellite folder name (auto-detected if empty)')
    parser.add_argument('--train_ratio',   default=0.8, type=float,
                        help='Fraction of classes used for training (default 0.8 → 160 train / 40 test)')
    parser.add_argument('--height',        default='150',
                        help='Height tag used in output path (default: 150)')
    parser.add_argument('--seed',          default=42, type=int)
    args = parser.parse_args()

    src = args.src

    # ── auto-detect view folder names ─────────────────────────────────────────
    drone_candidates     = ['drone_view_512', 'drone_view', 'drone', 'Drone']
    satellite_candidates = ['satellite-view', 'satellite_view', 'satellite', 'Satellite']

    drone_dir = os.path.join(src, args.drone_dir) if args.drone_dir else \
                find_view_dir(src, drone_candidates)
    sat_dir   = os.path.join(src, args.satellite_dir) if args.satellite_dir else \
                find_view_dir(src, satellite_candidates)

    if drone_dir is None or not os.path.isdir(drone_dir):
        print(f'[ERROR] Cannot find drone folder in {src}')
        print(f'        Tried: {drone_candidates}')
        print(f'        Available: {os.listdir(src)}')
        return
    if sat_dir is None or not os.path.isdir(sat_dir):
        print(f'[ERROR] Cannot find satellite folder in {src}')
        print(f'        Tried: {satellite_candidates}')
        print(f'        Available: {os.listdir(src)}')
        return

    print(f'Drone dir    : {drone_dir}')
    print(f'Satellite dir: {sat_dir}')

    # ── get class list ─────────────────────────────────────────────────────────
    all_classes = sorted([d for d in os.listdir(drone_dir)
                          if os.path.isdir(os.path.join(drone_dir, d))])
    print(f'Total classes: {len(all_classes)}')

    random.seed(args.seed)
    random.shuffle(all_classes)
    n_train   = int(len(all_classes) * args.train_ratio)
    train_cls = sorted(all_classes[:n_train])
    test_cls  = sorted(all_classes[n_train:])
    print(f'Train classes: {len(train_cls)}  Test classes: {len(test_cls)}')

    dst    = args.dst
    height = args.height

    # ── build train split ─────────────────────────────────────────────────────
    print('\nCopying train split...')
    copy_classes(train_cls, drone_dir,
                 os.path.join(dst, 'train', height, 'drone'))
    copy_classes(train_cls, sat_dir,
                 os.path.join(dst, 'train', height, 'satellite'))

    # ── build test split ──────────────────────────────────────────────────────
    print('Copying test split...')
    for split in ['query_drone', 'gallery_drone']:
        copy_classes(test_cls, drone_dir,
                     os.path.join(dst, 'test', height, split))
    for split in ['query_satellite', 'gallery_satellite']:
        copy_classes(test_cls, sat_dir,
                     os.path.join(dst, 'test', height, split))

    print('\nDone! Output structure:')
    for root, dirs, files in os.walk(dst):
        dirs[:] = sorted([d for d in dirs if d not in
                          [os.path.basename(drone_dir),
                           os.path.basename(sat_dir)]])
        level = root.replace(dst, '').count(os.sep)
        indent = '  ' * level
        n_files = len([f for f in files
                       if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        folder = os.path.basename(root)
        if level <= 3:
            print(f'{indent}{folder}/  '
                  + (f'[{n_files} images]' if n_files else ''))
        if level > 3:
            dirs[:] = []   # stop descending into class folders


if __name__ == '__main__':
    main()
