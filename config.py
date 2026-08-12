from dataclasses import dataclass

@dataclass
class Config:
    """Complete hyperparameter configuration for DG-ReID."""
    # Model
    backbone: str = 'ViT-B/16'
    embed_dim: int = 512
    patch_dim: int = 768
    num_parts: int = 3
    num_domain_tokens: int = 4
    num_classes: int = 751  # updated dynamically
    num_source_domains: int = 2
    
    # Training
    num_epochs: int = 60
    stage1_epochs: int = 10
    stage2_epochs: int = 20
    stage3_epochs: int = 30
    lr: float = 5e-6
    lr_backbone: float = 5e-7
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    batch_size: int = 64
    num_instances: int = 4  # K in PK sampler
    
    # Loss Weights
    lambda_id: float = 1.0
    lambda_tri: float = 1.0
    lambda_i2t: float = 0.7
    lambda_apn_global: float = 0.3
    lambda_apn_local: float = 0.15
    lambda_adv: float = 0.1
    lambda_ortho: float = 0.05
    triplet_margin: float = 0.3
    label_smooth: float = 0.1
    
    # GRL
    grl_alpha_max: float = 1.0
    grl_warmup_epochs: int = 10
    
    # Data
    height: int = 256
    width: int = 128
    num_workers: int = 2
    data_root: str = './data'
    eval_interval: int = 5
    
    # Hardware
    device: str = 'cuda'
    fp16: bool = True
    
    # TT-DTA
    ttdta_enabled: bool = False
    ttdta_steps: int = 50
    ttdta_lr: float = 1e-3
    ttdta_lambda_div: float = 0.1
    ttdta_lambda_ortho: float = 0.05
