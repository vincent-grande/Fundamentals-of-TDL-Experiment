# CosMx interface topology

Code for Chapter 10 of *Fundamentals of Topological Deep Learning*. The experiment uses spatial transcriptomics from non-small-cell lung cancer to predict three properties of the tumor–immune interface around an immune-like cell. It compares a cell–region combinatorial complex neural network (CCNN) with spatial graph attention and DeepSet. [Book on arXiv](https://arxiv.org/abs/2612.26624)

## Reproduce the reported tables

Use Python 3.12 and run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook,test]'
python scripts/summarize_spatial_block_full.py --check
jupyter lab notebooks/01_cosmx_interface_topology.ipynb
```

The [notebook](notebooks/01_cosmx_interface_topology.ipynb) walks through the targets, the model and the evaluation using the [included run records](results/spatial_block_full/five_rotation_full_confirmation.json). It runs without a data download.

| Model | Primary test R² | Primary test MAE |
|---|---:|---:|
| Cell–region CCNN | **0.3895 ± 0.1834** | **0.5920 ± 0.0827** |
| Spatial graph attention | 0.2553 ± 0.0846 | 0.6801 ± 0.0713 |
| DeepSet | 0.2767 ± 0.0871 | 0.6711 ± 0.0649 |

Values are means ± population standard deviations across five split rotations at seed 42. The primary metrics average interface contact and sector asymmetry on standardized residual targets. Radial gradient is an auxiliary target with a loss weight of 0.25. Each rotation evaluates held-out spatial regions within the eight known samples. All five splits have zero shared cells after removing overlapping neighborhoods. [Per-rotation results](results/spatial_block_full/five_rotation_full_confirmation.md)

## Rerun the experiment

Preparation downloads eight archives (11.3 GB compressed) and builds 16,384 patches of 128 cells each. Budget at least 40 GB of disk space for the data, plus space for training outputs.

Training supports CPU and NVIDIA CUDA. The default `--device auto` uses CUDA when available and CPU otherwise. Use `--device cpu` or `--device cuda:0` to choose explicitly. The published runs used CUDA. To enable CUDA with PyTorch 2.6, install a wheel that matches your driver. [PyTorch installation instructions](https://docs.pytorch.org/get-started/previous-versions/)

```bash
(
  set -e
  python scripts/prepare_book_data.py
  for rotation in 0 1 2 3 4; do
    python scripts/write_spatial_block_folds.py \
      --config configs/spatial_block_full/folds.yaml --rotation "$rotation"
    for model in ccnn spatial_gat deepset; do
      python scripts/train_cosmx_nsclc_ccnn.py \
        --config "configs/spatial_block_full/${model}.yaml" --rotation "$rotation"
    done
  done
  python scripts/summarize_spatial_block_full.py
)
```

Use `--skip-download` if you already have the extracted flat files. Training recomputes the same split as the fold audit, fits the covers and target residualizer on training patches, and selects a checkpoint by primary validation R². New results and the regenerated summary go under `outputs/spatial_block_full/`.

[Dataset and terms](DATA_SOURCE_AND_ACKNOWLEDGMENT.md) · [Run settings and code](configs/README.md)

## Citation and license

If you use this code, please cite the book and [the source dataset](DATA_SOURCE_AND_ACKNOWLEDGMENT.md).

```bibtex
@misc{hajij2026fundamentals,
  title  = {Fundamentals of Topological Deep Learning: Domains, Operators, and Architectures},
  author = {Hajij, Mustafa and Grande, Vincent P. and Papamarkou, Theodore and
            Birdal, Tolga and Schaub, Michael T.},
  year   = {2026},
  eprint = {2612.26624},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url    = {https://arxiv.org/abs/2612.26624}
}
```

The code is released under the [MIT License](LICENSE), copyright 2026 Computational Network Science, RWTH Aachen University.