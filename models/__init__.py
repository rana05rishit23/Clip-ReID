"""DG-ReID: Models package."""
from models.backbone import CLIPBackbone
from models.domain_prompts import MultiGranularDomainPrompts
from models.grl import GradientReversalFunction, VisualDomainClassifier
from models.part_gat import PartVisibilityGAT
from models.viscoma import VisCoMA
from models.losses import CrossEntropyLabelSmooth, TripletLoss, DistanceWeightedAPNLoss, TotalLoss
from models.dg_reid_model import BNNeck, DGReIDModel

__all__ = [
    'CLIPBackbone',
    'MultiGranularDomainPrompts',
    'GradientReversalFunction',
    'VisualDomainClassifier',
    'PartVisibilityGAT',
    'VisCoMA',
    'CrossEntropyLabelSmooth',
    'TripletLoss',
    'DistanceWeightedAPNLoss',
    'TotalLoss',
    'BNNeck',
    'DGReIDModel'
]
