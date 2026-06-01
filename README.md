# CVGL — A Unified Benchmark for UAV Cross-View Geo-Localization

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x%20%2B%20CUDA-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Datasets" src="https://img.shields.io/badge/Datasets-University--1652%20%7C%20SUES--200-2E7D32">
  <img alt="Methods" src="https://img.shields.io/badge/Methods-7-purple">
</p>

A single, reproducible code base that re-implements **seven** representative
cross-view (drone ↔ satellite) image geo-localization methods behind one common
training / evaluation pipeline, and benchmarks them on **University-1652** and
**SUES-200** under identical data, seeds, and metrics.

> **中文简介**：本项目把 7 种主流无人机跨视角地理定位方法（LPN、Safe-Net、FSRA、
> Swin-B+DWDR、MCCG、Sample4Geo、CAMP）统一到同一套训练 / 评测流水线里，在
> University-1652 与 SUES-200 两个数据集上用相同的数据划分、随机种子和指标做公平对比。
> 一条命令即可复现任意一个「方法 × 数据集 × 种子」实验。

---

## ✨ What this project does

- **One interface, seven methods.** Every method is wrapped to the same
  `create_model(opt)` contract and registered in `models/MODEL_REGISTRY`, so you
  train/evaluate any of them with the *same* `train.py` / `test.py` and a single
  per-method YAML config.
- **Faithful recipes.** Each config mirrors the original paper / official repo
  (backbone, input size, partition blocks, loss, LR schedule, epochs) — see the
  table below.
- **Reproducible sweeps.** Fixed seeds (`42 / 123 / 2024`), deterministic
  cuDNN, and a one-command sweep (`7 methods × 2 datasets × 3 seeds = 42 runs`)
  with resume/skip support and automatic mean ± std aggregation.
- **Portable data layer.** Datasets are wired through symlinks and a
  `{data_root}` placeholder, so moving to another machine only needs
  `export UAV_DATA_ROOT=...` (or `--data_root`).
- **Two-direction evaluation** (drone→satellite and satellite→drone) with
  Recall@K / Recall@top-1% / mAP, plus a **per-altitude** breakdown
  (150/200/250/300 m) on SUES-200.

## 🧩 Supported methods

| Method | Backbone | Input | Epochs | Highlights |
|---|---|---|---|---|
| **[LPN](https://github.com/wtyhub/LPN)** | ResNet-50 | 256² | 120 | Square-ring local partition (block=4); 3-view (sat + street + drone) + Google extra |
| **[Safe-Net](https://github.com/AggMan96/Safe-Net)** | ViT-Small/16 + FAM | 256² | 120 | Feature-alignment module; per-group LR (FAM / backbone / head) |
| **[FSRA](https://github.com/Dmmm1997/FSRA)** | ViT-Small/16 | 512² | 120 | Feature segmentation & region alignment (block=3) + triplet |
| **[Swin-B + DWDR](https://github.com/wtyhub/DWDR)** | Swin-B | 224² | 120 | Decoupled representation / whitening (DWDR decouple loss) |
| **[MCCG](https://github.com/mode-str/crossview)** | ConvNeXt-Base | 384² | 200 | Multi-classifier cross-granularity (2 MCB heads + GAP) + triplet |
| **[Sample4Geo](https://github.com/Skyy93/Sample4Geo)** | ConvNeXt-Base | 384² | 54 | Symmetric InfoNCE contrastive learning |
| **[CAMP](https://github.com/Mabel0403/CAMP)** | ConvNeXt | 384² | 54 | Context-aware feature learning + InfoNCE/PCA composite loss |

> Each method is **adapted from the authors' original paper / official
> implementation** into this common framework; please cite and respect the
> licenses of the upstream works (see [Acknowledgements](#-acknowledgements)).

## 📁 Repository structure

```
CVGL/
├── configs/                 # 14 YAML configs = 7 methods × {university, sues200}
├── data/                    # data layer (code only; datasets are linked in at setup)
│   ├── make_dataloader.py   #   loaders incl. 2-view / 3-view paths
│   └── augmentation.py
├── models/                  # the 7 methods + shared backbones
│   ├── __init__.py          #   MODEL_REGISTRY + create_model()
│   ├── lpn.py  fsra.py  safe.py  mccg.py  camp.py  sample4geo.py  dwdr.py
│   ├── backbones/           #   ViT + ClassBlock shared by the ViT-family methods
│   └── camp_pkg/ dwdr_pkg/ mccg_pkg/ sample4geo_pkg/   # per-method internals
├── scripts/
│   ├── prepare_data.py      #   build University-1652 / SUES-200 links + split
│   ├── download_pretrained.sh
│   ├── run_experiment.py    #   one (model, dataset, seed): train → test → JSON
│   ├── run_all.sh           #   full 42-run sweep (resume-safe)
│   ├── smoke_all.sh         #   2-epoch plumbing check for every method
│   └── aggregate.py         #   results/*.json → mean ± std
├── train.py  test.py  evaluate_gpu.py  utils.py
├── requirements.txt
└── README.md
```

> `pretrained/`, `checkpoints/`, `logs/`, `results/` and the dataset folders are
> **not** shipped — they are created by the setup/training steps below.

## ⚙️ Installation

```bash
# 1. Create an environment (Python 3.11 recommended)
conda create -n cvgl python=3.11 -y
conda activate cvgl

# 2. Install PyTorch matching your CUDA toolkit — see https://pytorch.org
#    Reference dev box: torch 2.10 + CUDA, single RTX 4090.
pip install torch torchvision

# 3. Install the rest
pip install -r requirements.txt
```

## 🔡 Pretrained backbones

```bash
bash scripts/download_pretrained.sh
```

Downloads into `pretrained/`:

- `vit_small_p16_224-15ec54c9.pth` — shared by the ViT-family methods (FSRA, Safe-Net)
- `resnet50-19c8e357.pth` — LPN

ConvNeXt-Base (MCCG / CAMP / Sample4Geo) and Swin-B (DWDR) are pulled
automatically by `timm` on first run and cached.

## 🗂️ Data preparation

This benchmark uses two datasets (obtain them from their official sources):

- **University-1652** — drone / satellite / street views of 1652 buildings
- **SUES-200** — drone images at four altitudes (150 / 200 / 250 / 300 m)

Point the script at the parent folder that contains `University1652/` and
`SUES200/`:

```bash
python scripts/prepare_data.py --uav_root /path/to/UAV_Dataset
```

It will:

- symlink `University1652/` → `data/University-Release/`
- split SUES-200's 200 classes (seed=42, ratio 0.8) into **160 train / 40 test**
  and lay out `data/SUES-200/{train,test}/...`

Then point the framework at the processed `data/` directory (default already):

```bash
export UAV_DATA_ROOT=$(pwd)/data
```

## 🚀 Usage

**Quick smoke test** (2 epochs, full train→test path, a few minutes):

```bash
python scripts/run_experiment.py --model lpn --dataset university --seed 42 --smoke
```

**A single full experiment** — train, then evaluate both directions, write
`results/<name>.json`:

```bash
python scripts/run_experiment.py --model camp --dataset university --seed 42
# model ∈ {lpn, safe, fsra, dwdr, mccg, sample4geo, camp}
# dataset ∈ {university, sues200}
```

**The full sweep** (42 runs, resume-safe — re-run to continue where it stopped):

```bash
bash scripts/run_all.sh

# subsets via env vars:
MODELS="lpn camp" DATASETS="university" SEEDS="42" bash scripts/run_all.sh
FORCE=1 bash scripts/run_all.sh          # force re-run everything
```

**Aggregate** all finished runs into mean ± std:

```bash
python scripts/aggregate.py              # reads results/*.json
```

## 📏 Evaluation protocol & metrics

Two retrieval directions are evaluated for every run:

- **drone → satellite**: `query_drone` → `gallery_satellite`
- **satellite → drone**: `query_satellite` → `gallery_drone`

Metrics (`evaluate_gpu.py`, reported in %):

- **Recall@1 / @5 / @10**, **Recall@top-1%** (gallery-size adaptive), and **mAP (AP)**

On **SUES-200**, results are additionally broken down **per drone altitude**
(150 / 200 / 250 / 300 m). Each completed run is written to
`results/<model>_<dataset>_seed<seed>.json`.

## 🙏 Acknowledgements

This benchmark would not exist without the original works it builds on. Each
method here is **adapted from its authors' official implementation** — please
star and cite the upstream repositories:

| Method | Official repository |
|---|---|
| **LPN** | https://github.com/wtyhub/LPN |
| **Safe-Net** | https://github.com/AggMan96/Safe-Net |
| **FSRA** | https://github.com/Dmmm1997/FSRA |
| **Swin-B + DWDR** | https://github.com/wtyhub/DWDR |
| **MCCG** | https://github.com/mode-str/crossview |
| **Sample4Geo** | https://github.com/Skyy93/Sample4Geo |
| **CAMP** | https://github.com/Mabel0403/CAMP |

Please cite the corresponding papers and follow their licenses when you use the
adapted code here. The datasets **University-1652** and **SUES-200** are the
property of their original authors.

## 📄 License

The framework code in this repository is released for **academic / research
use**. It incorporates code adapted from multiple third-party methods, each
governed by its own upstream license — review and comply with those before
redistribution or commercial use.
