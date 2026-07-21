# Clustering Analysis of Dreamachine Drawings

Analysis pipeline for the unsupervised clustering of drawings collected after induction of stroboscopic visual hallucinations, accompanying “A Large-Scale Computer-Vision Mapping of the Geometric Structures of Stroboscopically-Induced Visual Hallucinations” (2026) by Ethan J. Grove, Trevor Hewitt, Anil K. Seth, Fiona Macpherson, and David J. Schwartzman.

## Repository contents

The pipeline consists of:

1. [Image preprocessing](notebooks/image_preprocessing.ipynb)
2. [DINOv2 embedding](notebooks/DINOv2_embedding.ipynb)
3. [PCA, UMAP, HDBSCAN clustering, and figure generation](notebooks/dm_cluster_main.ipynb)
4. [Location and attendance analysis](notebooks/location_attendance_analysis.ipynb)

Supporting files include:

- [Image preprocessing labels](data/image_preprocessing_labels.xlsx)
- [Cluster labels](data/cluster_labels.xlsx)
- [DINOv2 feature vectors](embeddings/feature_vectors_dict_DM_full_dino_48_augmentations_05092024.pt)
- Cached UMAP projections and the fitted HDBSCAN model in `outputs/`
- Shared configuration, plotting, and relabelling functions in [utils.py](utils.py)

## Data availability

The source and preprocessed Dreamachine drawings are not redistributed with this repository because permission to publish them has not been granted. The attendance dataset is also not redistributed because it is subject to access and data-sharing restrictions. The derived feature vectors, cluster labels, and preprocessing metadata needed for the analyses are included.

## Setup

Configure conda to use conda-forge with strict channel priority, then create the project environment:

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

Then edit `config.yaml` and enter paths only for datasets you are authorized to access:

```yaml
paths:
  raw_images: /path/to/raw_images
  preprocessed_images: /path/to/preprocessed_images
  attendance: /path/to/attendance.xlsx
```

Absolute paths and paths relative to the repository root are both supported. `config.yaml` is ignored by Git so that personal paths are not published. Repository files such as embeddings, labels, and cached models are resolved automatically, and the local notebooks can be opened from anywhere inside the cloned repository.

The drawing paths are required only for image preprocessing and image-based visualizations. The attendance path is required only for the attendance section of the location and attendance notebook.

The DINOv2 embedding notebook retains its separate Google Colab setup. It was run on an NVIDIA A100 GPU and requires an authorized image dataset, a CUDA-capable runtime, internet access for the initial `torch.hub` model download, and an updated Colab `PROJECT_DIR`.

## Expected outputs

The notebooks can regenerate:

- PCA-reduced feature vectors and UMAP projections
- HDBSCAN parameter-search results and a fitted clustering model
- Cluster visualizations used in Figures 3–5
- Location and attendance statistics when the restricted attendance data are available

The cached model and projections already present in `outputs/` are provided for analysis without rerunning the computationally intensive steps.
