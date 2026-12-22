"""Generate the self-contained Kaggle notebook and distributable source archive."""
import json
from pathlib import Path
import zipfile
import hashlib


def cell(kind, content):
    result = {'cell_type': kind, 'id': hashlib.sha256(content.encode()).hexdigest()[:12],
              'metadata': {}, 'source': content.splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def main():
    root = Path(__file__).parent
    sources = {}
    for pattern in ['*.py', 'src/*.py', 'tests/*.py', '*.txt', '*.md', '*.ini', '.gitignore', '.streamlit/*.toml']:
        for path in root.glob(pattern):
            if path.is_file():
                sources[path.relative_to(root).as_posix()] = path.read_text(encoding='utf-8')
    # Embed every source file so the notebook works even without an uploaded ZIP.
    setup = 'from pathlib import Path\nimport os, json\nPROJECT = Path("/kaggle/working/skin-project")\nPROJECT.mkdir(parents=True, exist_ok=True)\n'
    setup += 'SOURCES = ' + repr(sources) + '\n'
    setup += 'for name, content in SOURCES.items():\n    target = PROJECT / name\n    target.parent.mkdir(parents=True, exist_ok=True)\n    target.write_text(content, encoding="utf-8")\nos.chdir(PROJECT)\n'
    cells = [
        cell('markdown', '# Multimodal Explainable AI for Skin Disease Diagnosis\n\nResearch/education only. Enable a Kaggle GPU and attach `kmader/skin-cancer-mnist-ham10000`. Enable internet for ImageNet weights. No scores are prefilled. This notebook embeds the complete source project. Split by lesion; never tune on test results.'),
        cell('code', setup),
        cell('code', '%pip install -q -r requirements.txt\n'),
        cell('code', 'import torch\nprint("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())\nDATA = Path("/kaggle/input/skin-cancer-mnist-ham10000")\nassert (DATA / "HAM10000_metadata.csv").exists(), "Set DATA to the attached HAM10000 folder"\n'),
        cell('code', 'import subprocess, sys\ndef run(*args):\n    subprocess.run([sys.executable, *map(str, args)], check=True)\nrun("train.py", "--data", DATA, "--output", "outputs/audit", "--audit-only")\n'),
        cell('markdown', '## Train and select on validation only\nThe default B0 / 224px / batch 8 targets modest VRAM. Reduce batch size for OOM. Run all three baselines before evaluating. Change hyperparameters only with validation results; test evaluation below is the final step.'),
        cell('code', 'run("train.py", "--data", DATA, "--output", "outputs/run", "--epochs", 30, "--batch-size", 8)\n'),
        cell('code', 'import pandas as pd\nfrom IPython.display import display, Image as DisplayImage\nfor mode in ["image", "metadata", "multimodal"]:\n    display(pd.read_json(f"outputs/run/{mode}/history.json"))\n    display(DisplayImage(filename=f"outputs/run/{mode}/training_curves.png"))\nprint(Path("outputs/run/selection.json").read_text())\n'),
        cell('markdown', '## One-time held-out evaluation\nThe next cell consumes the frozen test set. Do not use its output to tune the model. Record actual results even if accuracy is below 90%.'),
        cell('code', 'run("evaluate.py", "--run", "outputs/run")\ndisplay(pd.read_csv("outputs/run/evaluation/comparison.csv"))\nprint(Path("outputs/run/evaluation/summary.json").read_text())\n'),
        cell('code', 'for mode in ["image", "metadata", "multimodal"]:\n    display(DisplayImage(filename=f"outputs/run/evaluation/{mode}/confusion_matrix.png"))\n    display(DisplayImage(filename=f"outputs/run/evaluation/{mode}/roc_curves.png"))\n'),
        cell('markdown', '## Example prediction and explanations\nThis demonstrates inference on an existing test image after evaluation, not a new tuning experiment. A model score is not a medical diagnosis. Attributions describe model behavior rather than causation.'),
        cell('code', 'from PIL import Image\nfrom src.inference import Predictor\nfrom src.explainability import grad_cam, metadata_shapley\nfrom config import CLASSES\nimport matplotlib.pyplot as plt\nfrom src.preprocessing import clinical_frame\npredictor = Predictor("outputs/run")\nexample = pd.read_csv("outputs/run/test.csv").iloc[0]\nimage = Image.open(example.path).convert("RGB")\nrow = clinical_frame(pd.DataFrame([example]))\nresult = predictor.predict(image, row)\nprint(result)\nx, z = predictor.inputs(image, row)\ntarget = CLASSES.index(result["category"])\ncam = grad_cam(predictor.model, x, z, target)\nfig, ax = plt.subplots(1, 2)\nax[0].imshow(image); ax[1].imshow(image.resize((predictor.size, predictor.size))); ax[1].imshow(cam, cmap="jet", alpha=.4)\nplt.show()\nshap = metadata_shapley(predictor.model, x, row, predictor.preprocessor, predictor.background, target)\nplt.barh(shap["features"], shap["values"]); plt.xlabel("Contribution to selected softmax score"); plt.show()\nprint(shap)\n'),
        cell('code', 'run("-m", "pytest", "-q")\nimport shutil\nshutil.make_archive("/kaggle/working/trained-skin-project", "zip", PROJECT)\n'),
        cell('markdown', 'Download the trained ZIP. Run `python -m streamlit run app.py` locally; choose the downloaded `outputs/run` folder and upload a JPEG/PNG. The app supports missing metadata. Consult a qualified healthcare professional for concerning lesions regardless of predictions. Dataset imbalance, skin-tone/site bias, false negatives and smartphone distribution shifts require external validation. Avoid identifiable uploads.'),
    ]
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                           'language_info': {'name': 'python', 'version': '3.12'}}, 'nbformat': 4, 'nbformat_minor': 5}
    notebooks = root / 'notebooks'
    notebooks.mkdir(exist_ok=True)
    (notebooks / 'multimodal_skin_diagnosis.ipynb').write_text(json.dumps(notebook, indent=1), encoding='utf-8')
    files = [root / name for name in sources] + list(notebooks.glob('*.ipynb')) + list((root / 'outputs').glob('*.json'))
    files += list((root / 'outputs').glob('*.xml'))
    files += [p for name in ['app-preview.jpg', 'app-metadata-preview.jpg']
              if (p := root / 'outputs' / name).exists()]
    run = root / 'outputs' / 'run'
    if run.exists():
        files += [p for p in run.rglob('*') if p.is_file() and p.name != 'last.pth' and p.suffix != '.tmp']
    with zipfile.ZipFile(root / 'multimodal-skin-diagnosis.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
    print('Created standalone Kaggle notebook and project ZIP; raw images and temporary/random test weights excluded.')


if __name__ == '__main__':
    main()
