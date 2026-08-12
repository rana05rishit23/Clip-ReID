# Generalizable Person Re-Identification via Vision-Language Models (DG-ReID)

This repository contains the official implementation of our research project for Domain Generalizable Person Re-Identification, building upon CLIP-ReID and Vision-Language models.

## Architecture Highlights
- **Backbone**: CLIP ViT-B/16 (frozen text encoder, frozen image encoder except last 2 blocks).
- **VisCoMA Module**: Visibility-Conditioned Cross-Modal Alignment dynamically modulates text tokens based on part visibility to prevent occlusion-induced misalignment.
- **PartVisibilityGAT**: Graph Attention Network for dynamic patch partitioning and visibility prediction.
- **Distance-Weighted APN Loss**: Utilizes EMA (Exponential Moving Average) running statistics for robust domain alignment.
- **TT-DTA**: Test-Time Domain Token Adaptation for inference on unseen domains.

## Project Structure
```text
.
├── config.py                    # Hyperparameters and configuration
├── train.py                     # Main training script (unified 60-epoch loop)
├── test_dataset.py              # CPU-friendly script for data exploration & verification
├── DG_ReID_Colab.ipynb          # Ready-to-run Google Colab notebook
├── requirements.txt             # Python dependencies
├── models/                      # Core neural network modules
│   ├── backbone.py              # CLIP backbone wrapper
│   ├── domain_prompts.py        # Multi-granular domain prompts
│   ├── part_gat.py              # PartVisibilityGAT
│   ├── viscoma.py               # VisCoMA alignment module
│   ├── dg_reid_model.py         # Final model assembly
│   └── losses.py                # Loss functions (Id, Triplet, APN)
└── utils/
    └── metrics.py               # Evaluation metrics (mAP, CMC)
```

## Getting Started (Colab - Recommended)
The easiest way to run the training pipeline is using Google Colab, as the model requires a GPU (e.g., T4 or better).
1. Open `DG_ReID_Colab.ipynb` in Google Colab.
2. Set Runtime -> Hardware Accelerator -> GPU.
3. Run all cells sequentially. The notebook will automatically download the Market-1501 dataset and begin training.

## Local Setup (CPU Data Exploration)
If you do not have a GPU, you can still explore the data and verify the pipeline on your local machine.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download Market-1501 dataset:**
   Place the dataset in the `data/Market-1501-v15.09.15/` directory.
3. **Run the dataset test script:**
   ```bash
   python test_dataset.py
   ```
   This will run data augmentations, test the dataloader, generate sample visualisations in the `output/` folder, and run a CPU forward pass.

## Training (Local / Server)
To train the model on a local machine or server with a GPU:
```bash
python train.py --data-root ./data --epochs 60 --device cuda
```

To evaluate a trained model:
```bash
python train.py --eval-only --resume checkpoints/best_model.pth --ttdta
```

## Documentation
Original research papers and architecture diagrams can be found in the `docs/` directory.
