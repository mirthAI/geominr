# Geometry-Aware Implicit Neural Reconstruction of Oblique Micro-Ultrasound Scans

Official PyTorch implementation of the paper above.

<p align="center">
  <a href="#citations-and-acknowledgements"><b>Paper</b></a> |
  <a href="#datasets"><b>Datasets</b></a> |
  <a href="#model"><b>Model</b></a> |
  <a href="#training"><b>Training</b></a> |
  <a href="#inference"><b>Inference</b></a>
</p>

<p align="center">
  <img src="figs/model.png" alt="geomINR network architecture" width="750">
</p>

We propose geomINR, a geometry-aware reconstruction framework that converts oblique micro-ultrasound slices into axial 3D volumes. The method combines cylindrical coordinate sampling with a generalized implicit neural representation to preserve ultrasound speckle texture and boundary detail while improving reconstruction quality over coordinate-matched trilinear interpolation.

## Requirements Installation
First, clone the repository to your local machine:

```bash
git clone https://github.com/mirthAI/geominr.git
cd geominr
```

To install the required packages, use:

```bash
pip install -e .
```

Optional ViT-S/2 baseline dependencies:

```bash
pip install -e ".[vit]"
```

Core requirements are Python >= 3.10, torch >= 2.12, numpy, SimpleITK, OmegaConf, einops, jaxtyping, torchmetrics, lpips, tqdm, and wandb. Training uses the **Muon** optimizer from `torch.optim`, which requires **torch >= 2.12**.

## Datasets
Our micro-ultrasound dataset is not publicly available. You can build your own processed dataset from micro-ultrasound DICOM scans with:

```bash
python data/data_build.py --help
```

The training pipeline expects processed data under `data/dataset/{train,val,test}`. The held-out test split used in the paper is listed in `data/test_ids.txt`.

Expected processed layout:

```bash
├── configs
├── data
│   ├── dataset
│   │   ├── train
│   │   ├── val
│   │   └── test
│   └── test_ids.txt
├── geominr
└── scripts
```

## Model

| Model | Config | Checkpoint |
| --- | --- | --- |
| geomINR | `configs/model/model.yaml` | Coming after publication |
| ViT-S/2 baseline | `configs/vit/vit_baseline.yaml` | Not provided |
| ArSSR baseline | `configs/arssr/arssr_baseline.yaml` | Not provided |

Ablation configs are under `configs/ablation/`.

### ArSSR two-slice baseline

Run these commands from the repository root with the train, val and test splits prepared as described above. The upstream ArSSR repository has no license, so fetch its implementation separately at the paper’s pinned commit.

```bash
git clone https://github.com/iwuqing/ArSSR external/ArSSR
git -C external/ArSSR checkout --detach 7e10fe0117efda7091d7ecda45c34a7202439642
python scripts/train-arssr.py --config configs/arssr/arssr_baseline.yaml
python scripts/train-arssr.py --config configs/arssr/arssr_baseline.yaml --set mode=test
```

Training selects the checkpoint with the highest validation PSNR in `output/arssr/best.pt`. Test mode loads it and prints patch-level means and sample standard deviations.

## Training
To start training geomINR, use:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train.py --config configs/model/model.yaml
```

Adjust `--nproc_per_node` for your GPU count. Any config field can be overridden inline:

```bash
--set train.num_epochs=50 wandb.enabled=false
```

## Evaluation
To evaluate geomINR, run:

```bash
python scripts/eval.py --config configs/model/model.yaml
```

Per-scene optimization baselines used in the paper live under `geominr/baselines/`:

```bash
python scripts/fit_baselines.py        --help
python scripts/eval_baselines.py       --help
python scripts/inference_baselines.py  --help
```

## Inference
To reconstruct axial volumes, run:

```bash
python scripts/inference.py --config configs/model/model.yaml
```

## Repository Structure

```bash
geominr/       core package (config, models/{HAT, ViT, utils}, baselines)
scripts/       train / eval / inference entry points (+ baselines, ViT)
configs/model/ geomINR reference recipe
configs/ablation/ geomINR ablation recipes
configs/vit/   ViT baseline recipe
data/          data loaders and dataset-build utilities
docs/adr/      architecture decision records
figs/          README and paper figures
```

## References
The encoder code in `geominr/models/HAT/` is adapted from [HAT: Hybrid Attention Transformer](https://github.com/XPixelGroup/HAT).

## Citations and Acknowledgements
If you use this code, please cite our paper:

```bibtex
@article{chojnowski2026geominr,
  title={Geometry-Aware Implicit Neural Reconstruction of Oblique Micro-Ultrasound Scans},
  author={Chojnowski, Harrison and Ates, Gorkem Can and Brisbane, Wayne G. and Shao, Wei},
  year={2026}
}
```

The final BibTeX entry and DOI will be added on publication. See [`CITATION.cff`](CITATION.cff).

## License
This project is released under the MIT License, except HAT-derived code in `geominr/models/HAT/`, which is licensed under Apache-2.0. See [`LICENSE`](LICENSE), [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt), and [`NOTICE`](NOTICE).
