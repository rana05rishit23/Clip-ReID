"""Loss functions for DG-ReID."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

class CrossEntropyLabelSmooth(nn.Module):
    """Cross Entropy with Label Smoothing."""
    def __init__(self, num_classes: int, epsilon: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.logsoftmax = nn.LogSoftmax(dim=1)
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        lp = self.logsoftmax(logits)
        oh = torch.zeros_like(lp).scatter_(1, targets.unsqueeze(1), 1)
        sm = (1 - self.epsilon) * oh + self.epsilon / self.num_classes
        return (-sm * lp).mean(0).sum()

class TripletLoss(nn.Module):
    """Triplet Loss with hard mining."""
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)
    
    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(features, features, p=2)
        mask = labels.unsqueeze(0).eq(labels.unsqueeze(1))
        dp = torch.stack([dist[i][mask[i]].max() for i in range(len(labels))])
        dn = torch.stack([dist[i][~mask[i]].min() for i in range(len(labels))])
        return self.ranking_loss(dn, dp, torch.ones_like(dn))

class DistanceWeightedAPNLoss(nn.Module):
    """Distance-Weighted Adaptive Prototype Network Loss."""
    def __init__(self, num_domains: int = 2, feat_dim: int = 768, margin: float = 0.3, temperature: float = 0.1, momentum: float = 0.1):
        super().__init__()
        self.margin = margin
        self.temperature = temperature
        self.momentum = momentum
        self.num_domains = num_domains
        self.register_buffer('running_mu', torch.zeros(num_domains, feat_dim))
        self.register_buffer('running_std', torch.ones(num_domains, feat_dim))
    
    @torch.no_grad()
    def update_running_stats(self, patches: torch.Tensor, domain_labels: torch.Tensor):
        for d in range(self.num_domains):
            m = (domain_labels == d)
            if m.sum() > 0:
                f = patches[m]
                self.running_mu[d] = (1 - self.momentum) * self.running_mu[d] + self.momentum * f.mean(dim=(0,1))
                self.running_std[d] = (1 - self.momentum) * self.running_std[d] + self.momentum * f.std(dim=(0,1))
    
    def forward(self, img_cls: torch.Tensor, img_patches: torch.Tensor, text_pos: torch.Tensor, text_neg: torch.Tensor, domain_labels: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.update_running_stats(img_patches, domain_labels)
        img_cls, text_pos, text_neg = [F.normalize(t, dim=-1) for t in [img_cls, text_pos, text_neg]]
        sp = (img_cls * text_pos).sum(-1)
        sn = (img_cls * text_neg).sum(-1)
        mu_x, std_x = img_patches.mean(1), img_patches.std(1)
        sd = torch.cdist(mu_x, self.running_mu) + torch.cdist(std_x, self.running_std)
        w = torch.exp(-sd[torch.arange(len(domain_labels)), domain_labels] / self.temperature)
        return (F.relu(sn - sp + self.margin) * w).mean()

class TotalLoss(nn.Module):
    """Combined Loss for the entire model."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.id_loss = CrossEntropyLabelSmooth(cfg.num_classes, cfg.label_smooth)
        self.tri_loss = TripletLoss(cfg.triplet_margin)
        self.apn_loss = DistanceWeightedAPNLoss(cfg.num_source_domains, cfg.patch_dim)
        self.domain_ce = nn.CrossEntropyLoss()
    
    def forward(self, outputs: Dict[str, torch.Tensor], pids: torch.Tensor, domain_labels: torch.Tensor, epoch: int) -> Tuple[torch.Tensor, Dict[str, float]]:
        losses = {}
        losses['id'] = self.cfg.lambda_id * self.id_loss(outputs['id_logits'], pids)
        losses['tri'] = self.cfg.lambda_tri * self.tri_loss(outputs['cls_features'], pids)
        if epoch >= (self.cfg.stage1_epochs + self.cfg.stage2_epochs):
            losses['adv'] = self.cfg.lambda_adv * self.domain_ce(outputs['domain_logits'], domain_labels)
        losses['ortho'] = self.cfg.lambda_ortho * outputs['ortho_loss']
        total = sum(losses.values())
        return total, {k: v.item() for k, v in losses.items()}
