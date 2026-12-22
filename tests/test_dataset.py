import numpy as np
import pandas as pd
import pytest
from PIL import Image
from config import CLASSES
from src.dataset import audit_dataset, make_splits


def test_grouped_splits_and_audit(tmp_path):
    rows = []
    rng = np.random.default_rng(42)
    for dx in CLASSES:
        for lesion in range(25):
            for view in range(2):
                image_id = f'{dx}_{lesion}_{view}'
                Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(tmp_path / f'{image_id}.png')
                rows.append(dict(image_id=image_id, lesion_id=f'{dx}_{lesion}', dx=dx, age=40, sex='male', localization='back'))
    pd.DataFrame(rows).to_csv(tmp_path / 'HAM10000_metadata.csv', index=False)
    df, report = audit_dataset(tmp_path)
    assert report['rows'] == 350
    splits = make_splits(df)
    assert sum(map(len, splits.values())) == len(df)
    assert not set(splits['train'].lesion_id) & set(splits['test'].lesion_id)
    # Conflicting copies must fail, rather than silently leaking across splits.
    (tmp_path / f'{rows[-1]["image_id"]}.png').write_bytes((tmp_path / f'{rows[0]["image_id"]}.png').read_bytes())
    with pytest.raises(ValueError, match='conflicting'):
        audit_dataset(tmp_path)
