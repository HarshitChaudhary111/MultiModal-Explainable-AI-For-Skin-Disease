"""Grad-CAM and exact three-player empirical-background Shapley values."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from config import FEATURES
from src.preprocessing import clinical_frame


def grad_cam(model, image, metadata, class_index):
    if model.mode == 'metadata':
        raise ValueError('Metadata-only models have no image activation map.')
    model.eval()
    captured = {}
    def hook(module, inputs, output):
        captured['activation'] = output
    handle = model.image_encoder[-1].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = model(image.detach().requires_grad_(True), metadata)
            activation = captured['activation']
            gradient = torch.autograd.grad(logits[:, class_index].sum(), activation)[0]
            cam = (activation * gradient.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, size=image.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
            cam -= cam.min()
            cam /= cam.max().clamp(min=1e-8)
            return cam.detach().cpu().numpy()
    finally:
        handle.remove()


def metadata_shapley(model, image, row, preprocessor, background, class_index):
    """Exact Shapley enumeration (8 coalitions, 3 raw-feature players).

    v(S) = mean_background p(class | fixed image, observed metadata in S,
    remaining raw metadata from a joint training-background row). One-hot
    columns for each categorical feature move together. The image is fixed;
    these values are contributions to the *full fusion model's* softmax score.
    This is empirical interventional SHAP, not a causal/conditional estimate.
    """
    row, background = clinical_frame(row), clinical_frame(background)
    if len(row) != 1 or len(background) == 0:
        raise ValueError('One query and a nonempty training background are required.')
    model.eval()
    values = {}
    device = next(model.parameters()).device
    with torch.no_grad():
        image_features = model.encode_image(image) if model.mode != 'metadata' else None
        for mask in range(8):
            hybrid = background.copy()
            for j, feature in enumerate(FEATURES):
                if mask & (1 << j):
                    hybrid[feature] = row.iloc[0][feature]
            encoded = torch.tensor(preprocessor.transform(hybrid), dtype=torch.float32, device=device)
            # Small chunks limit memory usage on a 4 GB GPU.
            scores = []
            for chunk in encoded.split(8):
                features = image_features.expand(len(chunk), -1) if image_features is not None else None
                scores.extend(model.forward_with_image_features(features, chunk).softmax(1)[:, class_index].cpu().tolist())
            values[mask] = float(np.mean(scores))
    phi = np.zeros(3)
    for j in range(3):
        for mask in range(8):
            if not mask & (1 << j):
                count = mask.bit_count()
                weight = math.factorial(count) * math.factorial(2-count) / math.factorial(3)
                phi[j] += weight * (values[mask | (1 << j)] - values[mask])
    return {'features': FEATURES, 'values': phi.tolist(), 'base_value': values[0],
            'score': values[7], 'method': 'Exact empirical interventional Shapley (3 raw feature groups)',
            'background_rows': len(background)}
