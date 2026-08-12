"""CLIP ViT-B/16 Backbone."""
import torch
import torch.nn as nn
import clip

class CLIPBackbone(nn.Module):
    """CLIP ViT-B/16 Backbone with modified freezing and separate projection layer."""
    def __init__(self, name: str = 'ViT-B/16'):
        super().__init__()
        self.clip_model, _ = clip.load(name, device='cpu', jit=False)
        self.clip_model = self.clip_model.float()
        
        # Freeze text encoder
        for p in self.clip_model.transformer.parameters(): 
            p.requires_grad = False
            
        for attr in ['token_embedding', 'positional_embedding', 'text_projection', 'ln_final']:
            obj = getattr(self.clip_model, attr)
            if isinstance(obj, nn.Parameter): 
                obj.requires_grad = False
            elif isinstance(obj, nn.Module):
                for p in obj.parameters(): 
                    p.requires_grad = False
        
        # Freeze image encoder except last 2 blocks
        for p in self.clip_model.visual.parameters(): 
            p.requires_grad = False
        for p in self.clip_model.visual.transformer.resblocks[-2:].parameters(): 
            p.requires_grad = True
        
        self.proj = nn.Linear(768, 512, bias=False)
    
    def encode_image(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encodes images to cls_token and patch_tokens."""
        v = self.clip_model.visual
        x = v.conv1(images)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_e = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], device=x.device, dtype=x.dtype)
        x = torch.cat([cls_e, x], dim=1)
        x = x + v.positional_embedding[:x.shape[1], :].to(x.dtype)
        x = v.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = v.transformer(x)
        x = x.permute(1, 0, 2)
        cls_token = v.ln_post(x[:, 0, :])
        patch_tokens = x[:, 1:, :]
        return cls_token, patch_tokens
    
    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """Encodes text to features."""
        with torch.no_grad():
            return self.clip_model.encode_text(text_tokens).float()
