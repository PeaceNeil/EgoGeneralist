import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from src.schedulers.hold_cosine import HoldCosineAnnealingLR

from src.pipelines.egogeneralist import EgoGeneralist
from src.models.skeleton_latent_action_decoder import WanSkeletonLatentActionDecoder
from src.trainers.egogeneralist_trainer import (
    InferencePreviewCallback, ModelCheckpointCallback, SkeletonLatentActionReconstructionCallback,
    TensorboardLoggingCallback, Trainer,
)
from src.dataset import EgoDexOnlineActionVideoDataset, EgoDexOnlinePosegridDataset


DATASET_REGISTRY = {
    'EgoDexOnlinePosegridDataset': EgoDexOnlinePosegridDataset,
    'EgoDexOnlineActionVideoDataset': EgoDexOnlineActionVideoDataset,
}


MODEL_REGISTRY = {
    'EgoGeneralist': EgoGeneralist,
    'WanSkeletonLatentActionDecoder': WanSkeletonLatentActionDecoder,
}

OPTIMIZER_REGISTRY = {
    'AdamW': AdamW,
}

SCHEDULER_REGISTRY = {
    'CosineAnnealingLR': CosineAnnealingLR,
    'HoldCosineAnnealingLR': HoldCosineAnnealingLR,
}

CALLBACK_REGISTRY = {
    'ModelCheckpointCallback': ModelCheckpointCallback,
    'TensorboardLoggingCallback': TensorboardLoggingCallback,
    'InferencePreviewCallback': InferencePreviewCallback,
    'SkeletonLatentActionReconstructionCallback': SkeletonLatentActionReconstructionCallback,
}   


TRAINER_REGISTRY = {
    'Trainer': Trainer,
}
