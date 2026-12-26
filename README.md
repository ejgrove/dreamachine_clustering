# Code repository for **“A Large-Scale Computer-Vision Mapping of the Geometric Structures of Stroboscopically-Induced Visual Hallucinations” (2026)**

## Contents

Analysis:
1. [Image preprocessing](notebooks/image_preprocessing.ipynb)
2. [DINOv2 embedding](notebooks/DINOv2_embedding.ipynb)
  - Google Colab setup, run on an NVIDIA A100 GPU.
4. [PCA, UMAP, HDBSCAN clustering, and figure generation](notebooks/dm_cluster_main.ipynb)
5. [Location and attendance analysis](notebooks/location_attendance_analysis.ipynb)

Preprocessing Data and Results:
- [Image preprocessing labels](data/image_preprocessing_labels.xlsx)
- [Cluster labels](data/cluster_labels.xlsx)
- [DINOv2 feature vectors](embeddings/feature_vectors_dict_DM_full_dino_48_augmentations_05092024.pt)
- Saved UMAP projections and the fitted HDBSCAN model in `outputs/`

## Data availability

The source and preprocessed Dreamachine drawings are not redistributed with this repository because they are under copyright, but are available here <https://dreamachine.world>. The attendance dataset is also not redistributed. The feature vectors derived from the drawings, cluster labels, and preprocessing metadata needed for the analyses are included.

## Setup

Create project environment and install requirements from environment.yml. 

For example, with conda:
```bash
conda config --add channels conda-forge
conda config --set channel_priority strict
conda env create -f environment.yml
conda activate dreamachine_clustering
```

Create a local configuration file:

```bash
cp config.example.yaml config.yaml
```

Then edit `config.yaml` and enter paths for datasets:
- The drawing paths are required only for image preprocessing and image-based visualizations. The attendance path is required only for the attendance section of the location and attendance notebook. The code for these analyses is included. 
```yaml
paths:
  raw_images: /path/to/raw_images
  preprocessed_images: /path/to/preprocessed_images
  attendance: /path/to/attendance.xlsx
```
