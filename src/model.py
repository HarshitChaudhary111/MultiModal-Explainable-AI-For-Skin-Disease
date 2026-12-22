import warnings
import torch
from torch import nn
from torchvision.models import efficientnet_b0, efficientnet_b2, EfficientNet_B0_Weights, EfficientNet_B2_Weights


class SkinModel(nn.Module):
    def __init__(self, metadata_dim, mode='multimodal', backbone='b0', pretrained=False,
                 allow_random=False, dropout=.4):
        super().__init__()
        if mode not in {'image', 'metadata', 'multimodal'} or backbone not in {'b0', 'b2'}:
            raise ValueError('Invalid model configuration')
        self.mode = mode
        self.initialization = 'random'
        total = 0
        if mode != 'metadata':
            factory, weights = (efficientnet_b0, EfficientNet_B0_Weights.DEFAULT) if backbone == 'b0' else (efficientnet_b2, EfficientNet_B2_Weights.DEFAULT)
            try:
                base = factory(weights=weights if pretrained else None)
                self.initialization = 'imagenet' if pretrained else 'random'
            except Exception as exc:
                if not allow_random:
                    raise RuntimeError('Pretrained weights unavailable. Enable internet/cache weights or explicitly use --allow-random.') from exc
                warnings.warn(f'PRETRAINED DOWNLOAD FAILED: {exc}. Explicit random initialization fallback.')
                base = factory(weights=None)
            self.image_encoder = base.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            total += base.classifier[1].in_features
        if mode != 'image':
            self.clinical_encoder = nn.Sequential(nn.Linear(metadata_dim, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 32), nn.ReLU())
            total += 32
        self.classifier = nn.Sequential(nn.Linear(total, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 7))

    def encode_image(self, image):
        return self.pool(self.image_encoder(image)).flatten(1)

    def forward_with_image_features(self, image_features, metadata):
        """Reuse fixed image embeddings for clinical explanations in eval mode."""
        features = []
        if self.mode != 'metadata':
            features.append(image_features)
        if self.mode != 'image':
            features.append(self.clinical_encoder(metadata))
        return self.classifier(torch.cat(features, dim=1))

    def forward(self, image, metadata):
        image_features = self.encode_image(image) if self.mode != 'metadata' else None
        return self.forward_with_image_features(image_features, metadata)
