import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.utils.data.sampler import Sampler
from torch.autograd import Function
from PIL import Image
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import copy
import re
import glob
from tqdm.auto import tqdm

# Import model and config
from config import Config
from models.dg_reid_model import DGReIDModel
from models.losses import TotalLoss

# ---- Transforms ----
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

def build_train_transforms(h=256, w=128):
    import torchvision.transforms as T
    return T.Compose([
        T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(p=0.5),
        T.Pad(10),
        T.RandomCrop((h, w)),
        T.ToTensor(),
        T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        T.RandomErasing(p=0.5, scale=(0.02, 0.4)),
    ])

def build_test_transforms(h=256, w=128):
    import torchvision.transforms as T
    return T.Compose([
        T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])

# ---- Dataset Classes ----
class BaseReIDDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.data = []
    
    @property
    def num_pids(self):
        return len(set(item[1] for item in self.data))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path, pid, camid, domain_id = self.data[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, pid, camid, domain_id

class Market1501(BaseReIDDataset):
    DOMAIN_ID = 0
    def __init__(self, root, split='train', transform=None):
        super().__init__(root, transform)
        dirs = {'train': 'bounding_box_train', 'query': 'query', 'gallery': 'bounding_box_test'}
        dir_path = os.path.join(root, dirs[split])
        pat = re.compile(r'([-\d]+)_c(\d)')
        for p in sorted(glob.glob(os.path.join(dir_path, '*.jpg'))):
            fn = os.path.basename(p)
            if fn.startswith('-1') or fn.startswith('0000'): continue
            m = pat.search(fn)
            if m:
                pid, camid = int(m.group(1)), int(m.group(2))
                if pid == -1: continue
                self.data.append((p, pid, camid, self.DOMAIN_ID))

class MSMT17(BaseReIDDataset):
    DOMAIN_ID = 1
    def __init__(self, root, split='train', transform=None):
        super().__init__(root, transform)
        files = {'train': 'list_train.txt', 'query': 'list_query.txt', 'gallery': 'list_gallery.txt'}
        img_dir = 'mask_train_v2' if split == 'train' else 'mask_test_v2'
        list_path = os.path.join(root, files[split])
        if os.path.exists(list_path):
            with open(list_path) as f:
                for line in f:
                    parts = line.strip().split(' ')
                    img_path = os.path.join(root, img_dir, parts[0])
                    pid = int(parts[1])
                    camid = int(os.path.basename(parts[0]).split('_')[2])
                    self.data.append((img_path, pid, camid, self.DOMAIN_ID))

class OccludedDukeMTMC(BaseReIDDataset):
    DOMAIN_ID = 2
    def __init__(self, root, split='query', transform=None):
        super().__init__(root, transform)
        dirs = {'query': 'query', 'gallery': 'bounding_box_test'}
        dir_path = os.path.join(root, dirs[split])
        pat = re.compile(r'(\d+)_c(\d+)')
        if os.path.exists(dir_path):
            for p in sorted(glob.glob(os.path.join(dir_path, '*.jpg'))):
                m = pat.search(os.path.basename(p))
                if m:
                    pid, camid = int(m.group(1)), int(m.group(2))
                    self.data.append((p, pid, camid, self.DOMAIN_ID))

# ---- PK Sampler ----
class RandomIdentitySampler(Sampler):
    def __init__(self, data_source, batch_size=64, num_instances=4):
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = batch_size // num_instances
        self.index_dic = defaultdict(list)
        if hasattr(data_source, 'datasets'):
            offset = 0
            for ds in data_source.datasets:
                for i, item in enumerate(ds.data):
                    self.index_dic[item[1]].append(i + offset)
                offset += len(ds)
        elif hasattr(data_source, 'data'):
            for i, item in enumerate(data_source.data):
                self.index_dic[item[1]].append(i)
        self.pids = list(self.index_dic.keys())
    
    def __iter__(self):
        batch_idxs_dict = defaultdict(list)
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = list(np.random.choice(idxs, size=self.num_instances, replace=True))
            random.shuffle(idxs)
            batch_idxs_dict[pid] = [idxs[i*self.num_instances:(i+1)*self.num_instances]
                                    for i in range(len(idxs) // self.num_instances)]
        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []
        while len(avai_pids) >= self.num_pids_per_batch:
            selected = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected:
                final_idxs.extend(batch_idxs_dict[pid].pop(0))
                if not batch_idxs_dict[pid]:
                    avai_pids.remove(pid)
        return iter(final_idxs)
    
    def __len__(self):
        return self.batch_size * (len(self.pids) // self.num_pids_per_batch)

# ---- Build DataLoaders ----
def build_dataloaders(cfg):
    train_tf = build_train_transforms(cfg.height, cfg.width)
    test_tf = build_test_transforms(cfg.height, cfg.width)
    
    train_datasets = []
    market_root = os.path.join(cfg.data_root, 'Market-1501-v15.09.15')
    if os.path.exists(market_root):
        ds = Market1501(market_root, 'train', train_tf)
        print(f"  Market-1501: {len(ds)} imgs, {ds.num_pids} IDs")
        train_datasets.append(ds)
    
    msmt_root = os.path.join(cfg.data_root, 'MSMT17_V2')
    if os.path.exists(msmt_root):
        ds = MSMT17(msmt_root, 'train', train_tf)
        print(f"  MSMT17: {len(ds)} imgs, {ds.num_pids} IDs")
        train_datasets.append(ds)
    
    if not train_datasets:
        print("No training data found!")
        return None, {}
    
    combined = ConcatDataset(train_datasets)
    sampler = RandomIdentitySampler(combined, cfg.batch_size, cfg.num_instances)
    train_loader = DataLoader(combined, batch_size=cfg.batch_size, sampler=sampler,
                              num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
    
    all_pids = set()
    for ds in train_datasets:
        all_pids.update(item[1] for item in ds.data)
    cfg.num_classes = len(all_pids)
    print(f"  Combined: {len(combined)} imgs, {cfg.num_classes} IDs")
    
    test_loaders = {}
    if os.path.exists(market_root):
        q = Market1501(market_root, 'query', test_tf)
        g = Market1501(market_root, 'gallery', test_tf)
        test_loaders['market1501'] = {
            'query': DataLoader(q, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers),
            'gallery': DataLoader(g, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)}
        print(f"  Market-1501 test: {len(q)} query, {len(g)} gallery")
    
    occ_root = os.path.join(cfg.data_root, 'Occluded_Duke')
    if os.path.exists(occ_root):
        q = OccludedDukeMTMC(occ_root, 'query', test_tf)
        g = OccludedDukeMTMC(occ_root, 'gallery', test_tf)
        test_loaders['occluded_duke'] = {
            'query': DataLoader(q, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers),
            'gallery': DataLoader(g, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)}
        print(f"  Occ-Duke test: {len(q)} query, {len(g)} gallery")
    
    return train_loader, test_loaders

# ---- Evaluation ----
def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)
    all_cmc, all_AP = [], []
    for q in range(num_q):
        order = indices[q]
        keep = ~((g_pids[order] == q_pids[q]) & (g_camids[order] == q_camids[q]))
        raw = matches[q][keep]
        if not np.any(raw): continue
        cmc = raw.cumsum(); cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        nr = raw.sum()
        cum = raw.cumsum()
        all_AP.append((np.array([cum[i]/(i+1.) for i in range(len(cum))]) * raw).sum() / nr)
    cmc = np.asarray(all_cmc).sum(0) / len(all_cmc)
    return cmc, np.mean(all_AP)

@torch.no_grad()
def evaluate(model, query_loader, gallery_loader, device):
    model.eval()
    def _extract(loader):
        feats, pids, camids = [], [], []
        for imgs, pid, camid, _ in tqdm(loader, desc='Extract', leave=False):
            imgs = imgs.to(device)
            gf, pf, vs = model.extract_features_and_parts(imgs)
            lf = model.backbone.proj(pf.sum(dim=1))
            g = F.normalize(gf, dim=1)
            l = F.normalize(lf, dim=1)
            feats.append(F.normalize(g + l, dim=1).cpu())
            pids.append(pid); camids.append(camid)
        return torch.cat(feats), torch.cat(pids).numpy(), torch.cat(camids).numpy()
    
    qf, qp, qc = _extract(query_loader)
    gf, gp, gc = _extract(gallery_loader)
    distmat = (1 - torch.mm(qf, gf.t())).numpy()
    cmc, mAP = eval_func(distmat, qp, gp, qc, gc)
    print(f"  mAP: {mAP:.1%} | R-1: {cmc[0]:.1%} | R-5: {cmc[4]:.1%} | R-10: {cmc[9]:.1%}")
    return cmc, mAP

# ---- TT-DTA ----
def ttdta_adapt(model, gallery_loader, cfg, device):
    print("Running TT-DTA...")
    for p in model.parameters(): p.requires_grad = False
    model.domain_prompts.domain_tokens.requires_grad = True
    opt = torch.optim.SGD([model.domain_prompts.domain_tokens], lr=cfg.ttdta_lr)
    
    all_patches = []
    model.eval()
    with torch.no_grad():
        for imgs, _, _, _ in tqdm(gallery_loader, desc='Gallery stats'):
            _, patches = model.backbone.encode_image(imgs.to(device))
            all_patches.append(patches.cpu())
    gallery_patches = torch.cat(all_patches)
    N = gallery_patches.shape[0]
    
    for step in range(cfg.ttdta_steps):
        idx = torch.randperm(N)[:256]
        patches = gallery_patches[idx].to(device)
        dt = model.domain_prompts()
        ip = model.backbone.proj(patches.mean(dim=1))
        sim = F.cosine_similarity(ip.unsqueeze(1), dt.unsqueeze(0), dim=-1)
        asgn = F.softmax(sim / 0.1, dim=1)
        ent = -(asgn * (asgn + 1e-8).log()).sum(1).mean()
        avg = asgn.mean(0)
        div = ((avg - 1./avg.shape[0])**2).sum()
        ort = model.domain_prompts.get_orthogonality_loss()
        loss = ent + cfg.ttdta_lambda_div * div + cfg.ttdta_lambda_ortho * ort
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1) % 10 == 0:
            print(f"  Step {step+1}/{cfg.ttdta_steps} | Loss: {loss.item():.4f}")
    
    for p in model.parameters(): p.requires_grad = True
    print("TT-DTA complete.")

# ---- GRL Alpha Schedule ----
def get_grl_alpha(epoch, cfg):
    s3 = cfg.stage1_epochs + cfg.stage2_epochs
    if epoch < s3: return 0.0
    return min(1.0, (epoch - s3) / max(cfg.grl_warmup_epochs, 1)) * cfg.grl_alpha_max

# ---- Training ----
def train_one_epoch(model, loader, optimizer, criterion, scaler, epoch, cfg, device):
    model.train()
    stage = 1 if epoch < cfg.stage1_epochs else (2 if epoch < cfg.stage1_epochs + cfg.stage2_epochs else 3)
    alpha = get_grl_alpha(epoch, cfg)
    total_loss = 0.0
    pbar = tqdm(loader, desc=f'Ep {epoch+1:02d} [S{stage}] a={alpha:.2f}')
    for imgs, pids, camids, domain_ids in pbar:
        imgs, pids, domain_ids = imgs.to(device), pids.to(device), domain_ids.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=cfg.fp16):
            out = model(imgs, grl_alpha=alpha)
            loss, ld = criterion(out, pids, domain_ids, epoch)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        pbar.set_postfix({k: f'{v:.3f}' for k, v in ld.items()})
    return total_loss / max(len(loader), 1)

# ---- Main ----
def main():
    import argparse
    parser = argparse.ArgumentParser(description='DG-ReID Training')
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--ttdta', action='store_true')
    args = parser.parse_args()
    
    cfg = Config()
    cfg.data_root = args.data_root
    cfg.num_epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.device = args.device
    cfg.ttdta_enabled = args.ttdta
    
    device = torch.device(cfg.device if torch.cuda.is_available() else 'cpu')
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    
    print("Building dataloaders...")
    train_loader, test_loaders = build_dataloaders(cfg)
    if train_loader is None and not args.eval_only:
        print("No training data found! Check data paths."); return
    
    print("Building model...")
    model = DGReIDModel(cfg.num_classes, cfg.num_source_domains, cfg).to(device)
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total: {total_p/1e6:.1f}M | Trainable: {train_p/1e6:.1f}M")
    
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device)['model'])
        print(f"Resumed from {args.resume}")
    
    if args.eval_only:
        for name, loaders in test_loaders.items():
            print(f"\nEval {name}:")
            evaluate(model, loaders['query'], loaders['gallery'], device)
        return
    
    # Optimizer with separate LRs
    bb_params = [p for n, p in model.named_parameters() if 'backbone' in n and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if 'backbone' not in n and p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params': bb_params, 'lr': cfg.lr_backbone},
        {'params': other_params, 'lr': cfg.lr}], weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.num_epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.fp16)
    criterion = TotalLoss(cfg).to(device)
    
    # Training loop
    best_mAP = 0.0
    os.makedirs('checkpoints', exist_ok=True)
    
    for epoch in range(cfg.num_epochs):
        avg_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, epoch, cfg, device)
        scheduler.step()
        print(f"  Avg Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}/{optimizer.param_groups[1]['lr']:.2e}")
        
        if (epoch + 1) % cfg.eval_interval == 0:
            for name, loaders in test_loaders.items():
                print(f"\nEval {name}:")
                cmc, mAP = evaluate(model, loaders['query'], loaders['gallery'], device)
                if mAP > best_mAP:
                    best_mAP = mAP
                    torch.save({'epoch': epoch+1, 'model': model.state_dict(), 'mAP': mAP, 'rank1': cmc[0]},
                               'checkpoints/best_model.pth')
                    print(f"  Saved best model! mAP={mAP:.1%}")
    
    print(f"\nTraining complete! Best mAP: {best_mAP:.1%}")
    
    # TT-DTA
    if cfg.ttdta_enabled and 'occluded_duke' in test_loaders:
        ttdta_adapt(model, test_loaders['occluded_duke']['gallery'], cfg, device)
        print("Post-TT-DTA Evaluation:")
        evaluate(model, test_loaders['occluded_duke']['query'], test_loaders['occluded_duke']['gallery'], device)

if __name__ == '__main__':
    main()
