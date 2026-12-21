# CosMx SMI NSCLC FFPE Dataset

NanoString Technologies generated these spatial transcriptomics data with a prototype 960-plex CosMx SMI panel. The experiment uses eight samples from five NSCLC tissues. Bruker Spatial Biology provides the dataset and its reuse terms. [Dataset page](https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/nsclc-ffpe-dataset/)

The [download manifest](configs/download_all8.yaml) lists the eight flat-file archives used in the experiment. Running `python scripts/prepare_book_data.py` from the repository root downloads the archives and builds the patch and target manifests. Downloads and derived data stay in `data/cosmx_nsclc/` by default.

Please cite He, S. et al. “High-plex imaging of RNA and proteins at subcellular resolution in fixed tissue by spatial molecular imaging.” *Nature Biotechnology* **40**, 1794–1806 (2022). [Paper](https://doi.org/10.1038/s41587-022-01483-z)
