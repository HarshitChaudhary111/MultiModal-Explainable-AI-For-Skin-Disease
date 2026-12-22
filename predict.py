"""Export one prediction and genuine model explanations from a trusted training run."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import CLASSES, DESCRIPTIONS, PLAIN_DESCRIPTIONS, CATEGORY_SOURCES
from src.inference import Predictor, validate_image
from src.explainability import grad_cam, metadata_shapley


def main():
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True)
    p.add_argument('--run', default='outputs/run')
    p.add_argument('--age', type=float)
    p.add_argument('--sex')
    p.add_argument('--localization')
    p.add_argument('--explain-class', choices=CLASSES)
    p.add_argument('--output', default='outputs/prediction')
    args = p.parse_args()
    image = validate_image(Path(args.image).read_bytes())
    predictor = Predictor(args.run)
    row = [{'age': args.age, 'sex': args.sex, 'localization': args.localization}]
    result = predictor.predict(image, row)
    selected = args.explain_class or result['category']
    x, z = predictor.inputs(image, row)
    cam = grad_cam(predictor.model, x, z, CLASSES.index(selected))
    attribution = metadata_shapley(predictor.model, x, row, predictor.preprocessor,
                                  predictor.background, CLASSES.index(selected))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result.update(description=DESCRIPTIONS[result['category']],
                  plain_language_description=PLAIN_DESCRIPTIONS[result['category']],
                  category_reference=CATEGORY_SOURCES[result['category']], explained_class=selected,
                  metadata_attribution=attribution, supplied_metadata=row[0],
                  limitations='Research/education only; not a diagnosis. Softmax scores are not calibrated '
                              'personal disease probabilities. Smartphone images may be outside the training '
                              'distribution. Explanations are not medical causation or proof of correctness. '
                              'Consult a qualified healthcare professional for concerning lesions regardless of this output.')
    (out / 'prediction.json').write_text(json.dumps(result, indent=2))
    rgb = np.asarray(image.resize((predictor.size, predictor.size))) / 255.
    overlay = np.clip(.6 * rgb + .4 * plt.get_cmap('jet')(cam)[..., :3], 0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, pixels, title in zip(axes, [image, cam, overlay], ['Original', f'Grad-CAM: {selected}', 'Overlay']):
        ax.imshow(pixels, cmap='jet' if title.startswith('Grad-CAM') else None)
        ax.set_title(title); ax.axis('off')
    fig.tight_layout(); fig.savefig(out / 'image_explanation.png', dpi=150, bbox_inches='tight', pad_inches=.12); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3))
    values = attribution['values']
    ax.barh(attribution['features'], values, color=['#be123c' if v < 0 else '#0369a1' for v in values])
    ax.axvline(0, color='gray'); ax.set_xlabel(f'Contribution to {selected} softmax score')
    fig.tight_layout(); fig.savefig(out / 'metadata_explanation.png', dpi=150, bbox_inches='tight', pad_inches=.12); plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
