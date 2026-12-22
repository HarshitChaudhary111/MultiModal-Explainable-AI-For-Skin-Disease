from io import BytesIO
import joblib
import pandas as pd
import pytest
import torch
from PIL import Image
from config import CLASSES
from src.inference import Predictor, validate_image
from src.model import SkinModel
from src.preprocessing import clinical_frame, make_preprocessor


def test_image_validation():
    b = BytesIO(); Image.new('RGB', (64, 80)).save(b, 'PNG')
    assert validate_image(b.getvalue()).size == (64, 80)
    with pytest.raises(ValueError):
        validate_image(b'not an image')
    b = BytesIO(); Image.new('RGB', (8, 8)).save(b, 'PNG')
    with pytest.raises(ValueError):
        validate_image(b.getvalue())


def test_checkpoint_roundtrip(tmp_path):
    # Synthetic/random model fixture is temporary and never delivered as trained weights.
    bg = clinical_frame([{'age': 30, 'sex': 'female', 'localization': 'back'}])
    p = make_preprocessor().fit(bg)
    dim = p.transform(bg).shape[1]
    model = SkinModel(dim).eval()
    (tmp_path / 'multimodal').mkdir()
    torch.save({'trained': True, 'classes': CLASSES, 'model_args': {'metadata_dim': dim},
                'state_dict': model.state_dict(), 'size': 64, 'dataset_fingerprint': 'fixture'}, tmp_path / 'multimodal/best.pth')
    joblib.dump(p, tmp_path / 'preprocessor.joblib')
    bg.to_csv(tmp_path / 'background.csv', index=False)
    predictor = Predictor(tmp_path)
    result = predictor.predict(Image.new('RGB', (64, 64)), [{}])
    assert set(result['probabilities']) == set(CLASSES)
    assert sum(result['probabilities'].values()) == pytest.approx(1, abs=1e-6)
    x, z = predictor.inputs(Image.new('RGB', (64, 64)), [{}])
    with torch.no_grad():
        torch.testing.assert_close(model(x, z), predictor.model(x, z))


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path)
