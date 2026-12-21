# CosMx spatial-block results

These results use 16,384 patches across eight NSCLC samples and five spatial-block rotations at model seed 42. The primary metrics average interface contact and sector asymmetry on standardized residuals. Values are mean ± population standard deviation.

## Per-rotation test results

| Family | Rotation | Selected epoch | Primary R² | Primary MAE | Interface R² | Radial R² | Sector R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cell-region CCNN | 0 | 5 | +0.0522 | 0.7520 | -0.3892 | +0.2456 | +0.4936 |
| Spatial GAT | 0 | 1 | +0.1620 | 0.8037 | +0.2626 | +0.0259 | +0.0614 |
| DeepSet | 0 | 3 | +0.2091 | 0.7874 | +0.2876 | +0.0742 | +0.1307 |
| Cell-region CCNN | 1 | 2 | +0.6058 | 0.5483 | +0.6029 | +0.3083 | +0.6087 |
| Spatial GAT | 1 | 2 | +0.3115 | 0.7167 | +0.4053 | +0.0151 | +0.2177 |
| DeepSet | 1 | 2 | +0.3717 | 0.6869 | +0.4951 | +0.1409 | +0.2483 |
| Cell-region CCNN | 2 | 4 | +0.4054 | 0.5156 | +0.4314 | +0.1886 | +0.3793 |
| Spatial GAT | 2 | 1 | +0.1491 | 0.6281 | +0.3146 | +0.0142 | -0.0164 |
| DeepSet | 2 | 1 | +0.2018 | 0.6043 | +0.3710 | +0.0806 | +0.0327 |
| Cell-region CCNN | 3 | 3 | +0.4727 | 0.5769 | +0.3789 | +0.1652 | +0.5665 |
| Spatial GAT | 3 | 1 | +0.3614 | 0.6381 | +0.4093 | +0.0066 | +0.3135 |
| DeepSet | 3 | 1 | +0.3943 | 0.6202 | +0.4566 | +0.0979 | +0.3321 |
| Cell-region CCNN | 4 | 11 | +0.4115 | 0.5673 | +0.2503 | +0.1589 | +0.5727 |
| Spatial GAT | 4 | 1 | +0.2924 | 0.6141 | +0.1882 | -0.0096 | +0.3966 |
| DeepSet | 4 | 6 | +0.2065 | 0.6568 | +0.1316 | +0.0659 | +0.2815 |
