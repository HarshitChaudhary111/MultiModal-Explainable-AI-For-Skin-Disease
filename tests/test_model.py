import numpy as np
import pandas as pd
import pytest
import torch
from src.model import SkinModel
from src.explainability import grad_cam, metadata_shapley
from src.preprocessing import make_preprocessor, clinical_frame


@pytest.mark.parametrize('mode', ['image', 'metadata', 'multimodal'])
def test_shapes_and_gradcam(mode):
    model = SkinModel(5, mode=mode).eval()
    x, z = torch.rand(1, 3, 64, 64), torch.rand(1, 5)
    with torch.no_grad():
        assert model(x, z).shape == (1, 7)
    if mode != 'metadata':
        cam = grad_cam(model, x, z, 0)
        assert cam.shape == (64, 64) and np.isfinite(cam).all()
        assert 0 <= cam.min() <= cam.max() <= 1


def test_exact_shapley_efficiency_and_image_dummy():
    bg = clinical_frame([{'age': 20, 'sex': 'female', 'localization': 'face'},
                         {'age': 50, 'sex': 'male', 'localization': 'back'}])
    p = make_preprocessor().fit(bg)
    dim = p.transform(bg).shape[1]
    x = torch.rand(1, 3, 64, 64)
    row = clinical_frame([{'age': 60, 'sex': 'male', 'localization': 'new'}])
    for mode in ['multimodal', 'image']:
        model = SkinModel(dim, mode=mode).eval()
        shap = metadata_shapley(model, x, row, p, bg, 0)
        assert abs(shap['base_value'] + sum(shap['values']) - shap['score']) < 1e-6
        with torch.no_grad():
            direct = model(x, torch.tensor(p.transform(row), dtype=torch.float32)).softmax(1)[0, 0].item()
        assert shap['score'] == pytest.approx(direct, abs=1e-6)
        if mode == 'image':
            np.testing.assert_allclose(shap['values'], 0, atol=1e-6)
