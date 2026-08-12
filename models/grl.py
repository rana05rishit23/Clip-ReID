"""Gradient Reversal Layer and Visual Domain Classifier."""
import torch
import torch.nn as nn
from torch.autograd import Function

class GradientReversalFunction(Function):
    """Gradient Reversal Function."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)
        
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output.neg() * ctx.alpha, None

class VisualDomainClassifier(nn.Module):
    """Visual Domain Classifier with Gradient Reversal."""
    def __init__(self, input_dim: int = 768, num_domains: int = 2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.BatchNorm1d(input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim // 2, num_domains)
        )
    
    def forward(self, x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """Forward pass through GRL then MLP."""
        return self.mlp(GradientReversalFunction.apply(x, alpha))
