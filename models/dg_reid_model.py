"""Domain Generalized Re-ID Model."""
import torch
import torch.nn as nn
from typing import Optional, Dict, Any

from models.backbone import CLIPBackbone
from models.domain_prompts import MultiGranularDomainPrompts
from models.grl import VisualDomainClassifier
from models.part_gat import PartVisibilityGAT
from models.viscoma import VisCoMA

class BNNeck(nn.Module):
    """Batch Normalization Neck."""
    def __init__(self, in_features: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(in_features)
        self.bn.bias.requires_grad_(False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)

class DGReIDModel(nn.Module):
    """DG-ReID Model Assembly."""
    def __init__(self, num_classes: int, num_domains: int = 2, cfg: Any = None):
        super().__init__()
        ed = cfg.embed_dim if cfg else 512
        pd = cfg.patch_dim if cfg else 768
        ndt = cfg.num_domain_tokens if cfg else 4
        
        self.backbone = CLIPBackbone()
        self.domain_prompts = MultiGranularDomainPrompts(ndt, ed)
        self.domain_classifier = VisualDomainClassifier(pd, num_domains)
        self.part_gat = PartVisibilityGAT(pd)
        self.viscoma = VisCoMA(ed)
        self.bn_neck = BNNeck(ed)
        self.classifier = nn.Linear(ed, num_classes, bias=False)
    
    def forward(self, images: torch.Tensor, text_tokens: Optional[torch.Tensor] = None, grl_alpha: float = 1.0) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        cls_token, patch_tokens = self.backbone.encode_image(images)
        part_features, vis_scores = self.part_gat(patch_tokens)
        domain_logits = self.domain_classifier(cls_token, grl_alpha)
        cls_proj = self.backbone.proj(cls_token)
        bn_feat = self.bn_neck(cls_proj)
        id_logits = self.classifier(bn_feat)
        
        result = {
            'cls_features': cls_proj, 
            'bn_features': bn_feat,
            'patch_tokens': patch_tokens, 
            'part_features': part_features,
            'vis_scores': vis_scores, 
            'domain_logits': domain_logits,
            'id_logits': id_logits, 
            'domain_tokens': self.domain_prompts(),
            'ortho_loss': self.domain_prompts.get_orthogonality_loss()
        }
        
        if text_tokens is not None:
            base_text = self.backbone.encode_text(text_tokens)
            result['viscoma_text_features'] = self.viscoma(vis_scores, base_text)
            result['text_features'] = base_text
        return result
    
    @torch.no_grad()
    def extract_features_and_parts(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract features for inference."""
        cls_token, patch_tokens = self.backbone.encode_image(images)
        cls_proj = self.backbone.proj(cls_token)
        bn_feat = self.bn_neck(cls_proj)
        part_features, vis_scores = self.part_gat(patch_tokens)
        return bn_feat, part_features, vis_scores
