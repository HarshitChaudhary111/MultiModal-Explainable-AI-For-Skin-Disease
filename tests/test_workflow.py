"""Exercise real CLI paths on synthetic fixtures; these are not clinical metrics."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from PIL import Image
from config import CLASSES


def test_train_evaluate_and_resume(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    rng = np.random.default_rng(3)
    rows = []
    for label in CLASSES:
        for i in range(25):
            name = f'{label}_{i}'
            Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(data / f'{name}.png')
            rows.append(dict(image_id=name, lesion_id=name, dx=label, age=20+i,
                             sex='male' if i % 2 else 'female', localization='back'))
    pd.DataFrame(rows).to_csv(data / 'HAM10000_metadata.csv', index=False)
    run = tmp_path / 'run'
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    def execute(*args):
        result = subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=240)
        assert result.returncode == 0, result.stdout + result.stderr
    base = ['train.py', '--data', str(data), '--output', str(run),
            '--epochs', '1', '--no-pretrained', '--batch-size', '16', '--size', '64', '--device', 'cpu']
    execute(*base)
    execute(*base, '--resume')
    execute('evaluate.py', '--run', str(run), '--device', 'cpu')
    assert (run / 'evaluation/comparison.csv').exists()
    assert (run / 'evaluation/results.md').exists()
    assert (run / 'metadata/training_curves.png').exists()


def test_streamlit_missing_artifacts(tmp_path):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file('app.py').run(timeout=30)
    assert not app.exception
    app.sidebar.text_input[0].set_value(str(tmp_path / 'absent-run')).run(timeout=30)
    assert not app.exception
    assert any('No trained checkpoint' in x.value for x in app.info)
