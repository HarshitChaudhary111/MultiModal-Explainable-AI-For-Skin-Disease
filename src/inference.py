from io import BytesIO
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from config import CLASSES
from src.dataset import image_transform
from src.model import SkinModel
from src.preprocessing import clinical_frame


def validate_image(data):
    if len(data) > 20 * 1024 * 1024:
        raise ValueError('Upload must be smaller than 20 MB.')
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in {'JPEG', 'PNG'}:
                raise ValueError('Only JPEG and PNG content is supported.')
            if min(im.size) < 32 or max(im.size) > 8192 or im.width * im.height > 32_000_000:
                raise ValueError('Image dimensions must be 32–8192 pixels, at most 32 megapixels.')
            im.load()
            return ImageOps.exif_transpose(im).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or unsafe image file.') from exc


class Predictor:
    def __init__(self, run, mode='multimodal', device='cpu'):
        self.run, self.device = Path(run), torch.device(device)
        checkpoint = self.run / mode / 'best.pth'
        if not checkpoint.exists():
            raise FileNotFoundError(f'No trained checkpoint at {checkpoint}. Run train.py first.')
        # Pickle artifacts must come from a trusted local training run.
        ck = torch.load(checkpoint, map_location=self.device, weights_only=False)
        if not ck.get('trained') or ck.get('classes') != CLASSES:
            raise ValueError('Checkpoint is untrained or has incompatible class mapping.')
        self.model = SkinModel(**ck['model_args']).to(self.device)
        self.model.load_state_dict(ck['state_dict'])
        self.model.eval()
        self.preprocessor = joblib.load(self.run / 'preprocessor.joblib')
        self.background = pd.read_csv(self.run / 'background.csv')
        self.size = ck['size']
        self.fingerprint = ck['dataset_fingerprint']

    def inputs(self, image, metadata):
        x = image_transform(self.size)(image).unsqueeze(0).to(self.device)
        z = torch.tensor(self.preprocessor.transform(clinical_frame(metadata)), dtype=torch.float32, device=self.device)
        if len(z) != 1:
            raise ValueError('Supply one metadata row.')
        return x, z

    def predict(self, image, metadata):
        x, z = self.inputs(image, metadata)
        with torch.no_grad():
            probabilities = self.model(x, z).softmax(1)[0].cpu().numpy()
        return {'category': CLASSES[int(np.argmax(probabilities))],
                'probabilities': dict(zip(CLASSES, probabilities.tolist()))}
