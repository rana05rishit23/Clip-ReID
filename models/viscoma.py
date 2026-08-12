"""Visibility-Conditioned Cross-Modal Alignment."""
import torch
import torch.nn as nn

class VisCoMA(nn.Module):
    """Visibility-Conditioned Cross-Modal Alignment.
    
    Modulates text embedding based on which body parts are visible.
    When a part is occluded (V_i ≈ 0), that part's text token is suppressed.
    
    Math: T_vis(v) = T_base + sum_i(V_i * p_i)
    """
    def __init__(self, embed_dim: int = 512, num_parts: int = 3):
        super().__init__()
        self.part_tokens = nn.Parameter(torch.randn(num_parts, embed_dim) * 0.02)
    
    def forward(self, vis_scores: torch.Tensor, base_text: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vis_scores: [B, 3, 1] per-part visibility
            base_text: [B, 512] base text features
        Returns:
            [B, 512] conditioned text features
        """
        gated = self.part_tokens.unsqueeze(0) * vis_scores  # [B, 3, 512]
        return base_text + gated.sum(dim=1)  # [B, 512]
