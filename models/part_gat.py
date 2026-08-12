"""Part Visibility Graph Attention Network."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class PartVisibilityGAT(nn.Module):
    """Part Visibility Graph Attention Network."""
    def __init__(self, dim: int = 768, num_parts: int = 3):
        super().__init__()
        self.num_parts = num_parts
        self.dim = dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.recon_gate = nn.Linear(dim, 1)
        self.vis_predictor = nn.Sequential(
            nn.Linear(dim, dim // 2), 
            nn.ReLU(inplace=True),
            nn.Linear(dim // 2, 1), 
            nn.Sigmoid()
        )
    
    def forward(self, patch_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Process patch tokens into parts and apply GAT."""
        B, N, C = patch_tokens.shape
        ps = N // self.num_parts
        parts = []
        for i in range(self.num_parts):
            s = i * ps
            e = (i+1) * ps if i < self.num_parts - 1 else N
            parts.append(patch_tokens[:, s:e, :].mean(dim=1))
        parts = torch.stack(parts, dim=1)  # [B, 3, 768]
        
        q, k, v = self.q_proj(parts), self.k_proj(parts), self.v_proj(parts)
        attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) / (self.dim ** 0.5), dim=-1)
        refined = torch.bmm(attn, v)
        vis = self.vis_predictor(refined)  # [B, 3, 1]
        
        # Reconstruction gate for heavily occluded parts
        gate = torch.sigmoid(self.recon_gate(refined))
        occ_mask = (vis < 0.4).float()
        recon_weight = gate * occ_mask
        reconstructed = recon_weight * refined + (1 - recon_weight) * parts
        
        return reconstructed * vis, vis
