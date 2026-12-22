import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torchvision import transforms as T
from config import CLASSES
from src.preprocessing import clinical_frame


def audit_dataset(root, report_path=None):
    root = Path(root)
    csv = root / 'HAM10000_metadata.csv'
    if not csv.exists():
        raise FileNotFoundError(f'Missing {csv}. Supply the original HAM10000 dataset; no data substituted.')
    df = pd.read_csv(csv)
    required = {'image_id', 'lesion_id', 'dx', 'age', 'sex', 'localization'}
    if required - set(df):
        raise ValueError(f'Missing columns: {required - set(df)}')
    if df[['image_id', 'lesion_id', 'dx']].isna().any().any():
        raise ValueError('Image, lesion, and target identifiers cannot be missing.')
    if df.image_id.duplicated().any() or df.duplicated().any():
        raise ValueError('Duplicate image identifiers or records found.')
    if set(df.dx) != set(CLASSES):
        raise ValueError(f'Expected seven categories {CLASSES}; found {sorted(df.dx.unique())}')
    if (df.groupby('lesion_id').dx.nunique() > 1).any():
        raise ValueError('Conflicting diagnoses within a lesion group.')
    clinical_frame(df)
    paths = {}
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            if p.stem in paths:
                raise ValueError(f'Ambiguous duplicate image file: {p.stem}')
            paths[p.stem] = p
    missing = set(df.image_id) - set(paths)
    if missing:
        raise ValueError(f'{len(missing)} missing images, including {sorted(missing)[:5]}')
    # Pixel hashes catch identical images even if differently encoded. Union their
    # lesion groups so identical pixels can never cross a split boundary.
    parent = {x: x for x in df.lesion_id}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    hashes, seen, duplicates = [], {}, 0
    for row in df.itertuples():
        with Image.open(paths[row.image_id]) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            if min(im.size) < 32:
                raise ValueError(f'Image too small: {row.image_id}')
            digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        if digest in seen:
            previous_group, previous_dx = seen[digest]
            if previous_dx != row.dx:
                raise ValueError('Identical pixels have conflicting targets.')
            parent[find(row.lesion_id)] = find(previous_group)
            duplicates += 1
        seen[digest] = (row.lesion_id, row.dx)
        hashes.append(digest)
    df['path'] = [str(paths[x].resolve()) for x in df.image_id]
    df['pixel_hash'] = hashes
    df['group'] = [find(x) for x in df.lesion_id]
    report = {'rows': len(df), 'image_files': len(paths), 'extra_files': len(set(paths)-set(df.image_id)),
              'expected_original_rows': 10015, 'original_size_matches': len(df) == 10015,
              'duplicate_pixels_grouped': duplicates, 'missing_values': df[list(required)].isna().sum().to_dict(),
              'normalized_missing_clinical': clinical_frame(df).isna().sum().to_dict(),
              'class_counts': df.dx.value_counts().to_dict()}
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=2))
    return df, report


def make_splits(df, seed=42):
    # Fixed test fold (~20%), then a validation fold (~20% of remaining).
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    trainval, test = next(splitter.split(df, df.dx, df.group))
    rest = df.iloc[trainval]
    train, val = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed + 1)
                      .split(rest, rest.dx, rest.group))
    result = {'train': rest.iloc[train].copy(), 'val': rest.iloc[val].copy(), 'test': df.iloc[test].copy()}
    for name, part in result.items():
        if set(part.dx) != set(CLASSES):
            raise ValueError(f'{name} lacks classes; more independent lesion groups are required.')
        for other, second in result.items():
            if name != other and (set(part.group) & set(second.group) or set(part.pixel_hash) & set(second.pixel_hash)):
                raise ValueError('Split contamination detected.')
    return result


def image_transform(size=224, training=False):
    ops = [T.Resize((size, size))]
    if training:
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(25),
                T.ColorJitter(.1, .1, .1, .02)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])


class SkinDataset(torch.utils.data.Dataset):
    def __init__(self, frame, preprocessor, size=224, training=False, load_images=True):
        self.frame = frame.reset_index(drop=True)
        self.meta = preprocessor.transform(clinical_frame(frame)).astype(np.float32)
        self.transform = image_transform(size, training)
        self.load_images, self.size = load_images, size

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        if self.load_images:
            with Image.open(row.path) as im:
                image = self.transform(ImageOps.exif_transpose(im).convert('RGB'))
        else:
            image = torch.empty(0)  # metadata baseline never reads or transfers image pixels
        return image, torch.from_numpy(self.meta[i]), CLASSES.index(row.dx)
