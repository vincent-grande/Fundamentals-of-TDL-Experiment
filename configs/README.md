# Experiment settings

[download_all8.yaml](download_all8.yaml) records the source archives. [ccnn.yaml](spatial_block_full/ccnn.yaml), [spatial_gat.yaml](spatial_block_full/spatial_gat.yaml) and [deepset.yaml](spatial_block_full/deepset.yaml) specify the three model families. Each training config runs one rotation, selected with `--rotation 0` through `--rotation 4`. Paths are relative to the YAML file. Output paths substitute the chosen rotation for `{rotation}`.

The partitioner splits each sample's patch centers into five contiguous blocks by recursive median cuts along the longest axis. Rotation `r` uses block `r` for test, block `(r + 1) mod 5` for validation and the remaining three blocks for training. Test patches take priority over validation, then training, when removing patches that share a cell. [folds.yaml](spatial_block_full/folds.yaml) uses the same partitioner to export the splits and overlap audits.

The three models use the same patches, train-fitted target residuals, weighted MSE, AdamW settings, gradient accumulation, epoch budget and checkpoint rule. Test evaluation uses the checkpoint with the best mean validation R² on interface contact and sector asymmetry.

| To change | Start here |
|---|---|
| Patch selection and inputs | [conversion.py](../src/cosmx_nsclc_ccnn/conversion.py) |
| Targets and residualization | [interface_topology.py](../src/cosmx_nsclc_ccnn/interface_topology.py) |
| Spatial splits | [spatial_split.py](../src/cosmx_nsclc_ccnn/spatial_split.py) |
| Complex construction | [complex.py](../src/cosmx_nsclc_ccnn/complex.py) |
| Models and training | [models.py](../src/cosmx_nsclc_ccnn/models.py), [training.py](../src/cosmx_nsclc_ccnn/training.py) |
