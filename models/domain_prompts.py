"""Multi-Granular Domain Prompts."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiGranularDomainPrompts(nn.Module):
    """Domain prompts module with shared tokens."""
    def __init__(self, num_tokens: int = 4, embed_dim: int = 512):
        super().__init__()
        self.num_tokens = num_tokens
        self.domain_tokens = nn.Parameter(torch.randn(num_tokens, embed_dim) * 0.02)
    
    def forward(self) -> torch.Tensor:
        """Returns the domain tokens."""
        return self.domain_tokens
    
    def get_orthogonality_loss(self) -> torch.Tensor:
        """Computes orthogonality loss among domain tokens."""
        G = F.normalize(self.domain_tokens, p=2, dim=1)
        return torch.norm(G @ G.t() - torch.eye(self.num_tokens, device=G.device), p='fro')
    
    def compose_prompts(self, base: torch.Tensor, domain: torch.Tensor) -> torch.Tensor:
        """Prepend domain tokens to base prompt."""
        B = base.shape[0]
        domain_expanded = domain.unsqueeze(0).expand(B, -1, -1)
        return torch.cat([domain_expanded, base], dim=1)
