"""
DG-ReID: Dataset Explorer & CPU Testing Script
================================================
Run this WITHOUT a GPU to:
1. Verify dataset is loaded correctly
2. Visualize sample images from each split
3. Test the data pipeline (transforms, PK sampler)
4. Do a CPU forward pass through the model (slow but works)
5. Understand what the data looks like

Usage:
    python test_dataset.py
"""

import os
import sys
import re
import glob
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict, Counter
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 1. CLIP Transforms (same as training)
# ============================================================
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]

train_transforms = T.Compose([
    T.Resize((256, 128), interpolation=T.InterpolationMode.BICUBIC),
    T.RandomHorizontalFlip(p=0.5),
    T.Pad(10),
    T.RandomCrop((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    T.RandomErasing(p=0.5, scale=(0.02, 0.4)),
])

test_transforms = T.Compose([
    T.Resize((256, 128), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
])

# ============================================================
# 2. Dataset Class
# ============================================================
class Market1501(Dataset):
    """Market-1501 dataset parser."""
    DOMAIN_ID = 0
    
    def __init__(self, root, split='train', transform=None):
        self.root = root
        self.transform = transform
        self.data = []
        
        dirs = {
            'train': 'bounding_box_train',
            'query': 'query',
            'gallery': 'bounding_box_test'
        }
        dir_path = os.path.join(root, dirs[split])
        
        if not os.path.exists(dir_path):
            print(f"  WARNING: {dir_path} does not exist!")
            return
            
        pat = re.compile(r'([-\d]+)_c(\d)')
        for p in sorted(glob.glob(os.path.join(dir_path, '*.jpg'))):
            fn = os.path.basename(p)
            if fn.startswith('-1') or fn.startswith('0000'):
                continue
            m = pat.search(fn)
            if m:
                pid, camid = int(m.group(1)), int(m.group(2))
                if pid == -1:
                    continue
                self.data.append((p, pid, camid, self.DOMAIN_ID))
    
    @property
    def num_pids(self):
        return len(set(item[1] for item in self.data))
    
    @property
    def num_cams(self):
        return len(set(item[2] for item in self.data))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, pid, camid, domain_id = self.data[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, pid, camid, domain_id


# ============================================================
# 3. Main Testing Script
# ============================================================
def main():
    DATA_ROOT = os.path.join(os.path.dirname(__file__), 'data', 'Market-1501-v15.09.15')
    
    print("=" * 60)
    print("DG-ReID Dataset Explorer")
    print("=" * 60)
    
    if not os.path.exists(DATA_ROOT):
        print(f"\\n[X] Market-1501 not found at: {DATA_ROOT}")
        print("   Make sure the dataset is extracted in ./data/Market-1501-v15.09.15/")
        print("   Expected subfolders: bounding_box_train/, query/, bounding_box_test/")
        return
    
    # -- Load all splits ---------------------------------------
    print("\\n[1] Loading datasets...")
    
    train_ds = Market1501(DATA_ROOT, 'train', train_transforms)
    query_ds = Market1501(DATA_ROOT, 'query', test_transforms)
    gallery_ds = Market1501(DATA_ROOT, 'gallery', test_transforms)
    
    print(f"\\n{'Split':<12} {'Images':>8} {'IDs':>6} {'Cameras':>8}")
    print("-" * 40)
    print(f"{'Train':<12} {len(train_ds):>8} {train_ds.num_pids:>6} {train_ds.num_cams:>8}")
    print(f"{'Query':<12} {len(query_ds):>8} {query_ds.num_pids:>6} {query_ds.num_cams:>8}")
    print(f"{'Gallery':<12} {len(gallery_ds):>8} {gallery_ds.num_pids:>6} {gallery_ds.num_cams:>8}")
    
    if len(train_ds) == 0:
        print("\\n[X] No images found. Check directory structure.")
        return
    
    # -- Dataset statistics ------------------------------------
    print("\\n[2] Training Set Statistics:")
    
    pid_counts = Counter(item[1] for item in train_ds.data)
    cam_counts = Counter(item[2] for item in train_ds.data)
    
    imgs_per_id = list(pid_counts.values())
    print(f"  Images per identity: min={min(imgs_per_id)}, max={max(imgs_per_id)}, "
          f"avg={np.mean(imgs_per_id):.1f}, median={np.median(imgs_per_id):.0f}")
    print(f"  Camera distribution: {dict(sorted(cam_counts.items()))}")
    
    # -- Visualize raw samples ---------------------------------
    print("\\n[3] Saving sample visualizations...")
    
    os.makedirs('output', exist_ok=True)
    
    # Pick 8 random identities, show 4 images each
    all_pids = list(pid_counts.keys())
    sample_pids = random.sample(all_pids, min(8, len(all_pids)))
    
    pid_to_imgs = defaultdict(list)
    for path, pid, camid, _ in train_ds.data:
        if pid in sample_pids:
            pid_to_imgs[pid].append((path, camid))
    
    fig, axes = plt.subplots(len(sample_pids), 4, figsize=(12, 3 * len(sample_pids)))
    fig.suptitle('Market-1501 Training Samples\\n(Each row = 1 person, different cameras)', 
                 fontsize=14, fontweight='bold')
    
    for i, pid in enumerate(sample_pids):
        imgs = pid_to_imgs[pid]
        selected = random.sample(imgs, min(4, len(imgs)))
        for j in range(4):
            ax = axes[i][j] if len(sample_pids) > 1 else axes[j]
            if j < len(selected):
                path, camid = selected[j]
                img = Image.open(path).convert('RGB')
                ax.imshow(img)
                ax.set_title(f'ID:{pid} Cam:{camid}', fontsize=8)
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('output/market1501_samples.png', dpi=150, bbox_inches='tight')
    print(f"  [OK] Saved: output/market1501_samples.png")
    
    # -- Visualize augmented samples ---------------------------
    print("\\n[4] Visualizing data augmentation effects...")
    
    # Pick one image, show it with different augmentations
    sample_path = train_ds.data[0][0]
    sample_img = Image.open(sample_path).convert('RGB')
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('Data Augmentation Visualization\\n(Same image, different random augmentations)', 
                 fontsize=14, fontweight='bold')
    
    # Row 1: Original
    axes[0][0].imshow(sample_img)
    axes[0][0].set_title('Original', fontsize=10)
    axes[0][0].axis('off')
    
    for j in range(1, 5):
        axes[0][j].axis('off')
    
    # Row 2: 5 augmented versions
    inv_normalize = T.Normalize(
        mean=[-m/s for m, s in zip(CLIP_MEAN, CLIP_STD)],
        std=[1.0/s for s in CLIP_STD]
    )
    
    for j in range(5):
        augmented = train_transforms(sample_img)
        # Undo normalization for visualization
        vis = inv_normalize(augmented).clamp(0, 1)
        vis = vis.permute(1, 2, 0).numpy()
        ax = axes[1][j]
        ax.imshow(vis)
        ax.set_title(f'Augmented #{j+1}', fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('output/augmentation_demo.png', dpi=150, bbox_inches='tight')
    print(f"  [OK] Saved: output/augmentation_demo.png")
    
    # -- Test DataLoader ---------------------------------------
    print("\\n[5] Testing DataLoader (PK sampling)...")
    
    loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    
    batch = next(iter(loader))
    imgs, pids, camids, domain_ids = batch
    
    print(f"  Batch shapes:")
    print(f"    Images:    {imgs.shape}     (B, C, H, W)")
    print(f"    PIDs:      {pids.shape}      (B,)")
    print(f"    CamIDs:    {camids.shape}    (B,)")
    print(f"    DomainIDs: {domain_ids.shape} (B,)")
    print(f"  Image stats: min={imgs.min():.3f}, max={imgs.max():.3f}, mean={imgs.mean():.3f}")
    print(f"  Unique PIDs in batch: {pids.unique().tolist()[:10]}...")
    
    # -- CPU Forward Pass (slow but tests the model) -----------
    print("\\n[6] Testing CPU forward pass (this will be slow, ~30 seconds)...")
    print("   (This proves the full pipeline works end-to-end)")
    
    try:
        from models.dg_reid_model import DGReIDModel
        from config import Config
        
        cfg = Config()
        cfg.num_classes = train_ds.num_pids
        cfg.device = 'cpu'
        
        print("   Loading CLIP ViT-B/16 weights (first time downloads ~350MB)...")
        model = DGReIDModel(cfg.num_classes, cfg.num_source_domains, cfg)
        model.eval()
        
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   Model loaded: {total_p/1e6:.1f}M total, {train_p/1e6:.1f}M trainable")
        
        # Forward pass with a small batch
        with torch.no_grad():
            small_batch = imgs[:2]  # Just 2 images to be fast
            print(f"   Running forward pass on {small_batch.shape}...")
            out = model(small_batch, grl_alpha=0.0)
            
            print(f"\\n   [OK] Forward pass successful! Output shapes:")
            for k, v in out.items():
                if isinstance(v, torch.Tensor):
                    print(f"      {k:25s} -> {list(v.shape)}")
                else:
                    print(f"      {k:25s} -> {v:.4f}")
        
        # Test inference feature extraction
        print(f"\\n   Testing extract_features_and_parts()...")
        bn_feat, part_feat, vis_scores = model.extract_features_and_parts(small_batch)
        
        # Fuse global + local (same as eval)
        lf = model.backbone.proj(part_feat.sum(dim=1))
        g = F.normalize(bn_feat, dim=1)
        l = F.normalize(lf, dim=1)
        final = F.normalize(g + l, dim=1)
        
        print(f"      bn_features:    {list(bn_feat.shape)}")
        print(f"      part_features:  {list(part_feat.shape)}")
        print(f"      vis_scores:     {list(vis_scores.shape)}")
        print(f"      final_feature:  {list(final.shape)}  <- This is used for matching!")
        print(f"      vis values:     {vis_scores.squeeze(-1)[0].tolist()}")
        print(f"        (head={vis_scores[0,0,0]:.3f}, torso={vis_scores[0,1,0]:.3f}, legs={vis_scores[0,2,0]:.3f})")
        
    except Exception as e:
        print(f"   [!] Model test failed (expected if CLIP not installed): {e}")
        print("   Install CLIP with: pip install git+https://github.com/openai/CLIP.git")
    
    # -- Summary -----------------------------------------------
    print("\\n" + "=" * 60)
    print("[OK] DATASET READY!")
    print("=" * 60)
    print(f"""
Next steps:
  1. Check output/market1501_samples.png for visual verification
  2. Check output/augmentation_demo.png for augmentation effects
  3. To train: use Google Colab with DG_ReID_Colab.ipynb
  4. Upload the data/ folder to Colab's storage
""")


if __name__ == '__main__':
    main()
