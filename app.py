
import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import CLASSES, DESCRIPTIONS, PLAIN_DESCRIPTIONS, CATEGORY_SOURCES
from src.inference import Predictor, validate_image
from src.explainability import grad_cam, metadata_shapley


def main():
    torch.set_num_threads(2)
    st.set_page_config(page_title='Multimodal Skin Research', layout='wide')
    st.title('Multimodal Explainable AI for Skin Disease Diagnosis')
    st.warning('Research and education only. This tool cannot diagnose disease or replace a dermatologist. '
               'Consult a qualified healthcare professional about a concerning lesion regardless of this model’s output.')
    st.caption('Seven HAM10000 categories • image + optional clinical metadata • Grad-CAM + exact Shapley explanations')
    run = st.sidebar.text_input('Training run folder', 'outputs/run')
    st.sidebar.caption('Only load artifacts from your own trusted training runs. Inference runs on CPU to conserve GPU memory.')
    try:
        predictor = Predictor(run)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        st.info(str(exc))
        st.code('python train.py --data data/HAM10000 --output outputs/run\npython evaluate.py --run outputs/run')
        return
    uploaded = st.file_uploader('Upload a lesion image (JPEG or PNG, up to 20 MB)', type=['jpg', 'jpeg', 'png'])
    st.info('The model was developed for dermatoscopic images. Smartphone photographs may be outside its training distribution. '
            'HAM10000 performance does not establish performance on other devices, skin types, or populations.')
    with st.form('clinical'):
        known_age = st.checkbox('Age is available', value=False)
        age = st.number_input('Age in years (used only when checked)', 0., 120., 40., 1.)
        sex = st.selectbox('Sex recorded in dataset', ['Not available', 'female', 'male'])
        locations = sorted(str(x) for x in predictor.background.localization.dropna().unique())
        # All training categories, not just the sampled SHAP background.
        encoder = predictor.preprocessor.named_transformers_['category'].steps[-1][1]
        locations = sorted(str(x) for x in encoder.categories_[1] if x != 'missing')
        location = st.selectbox('Anatomical location', ['Not available'] + locations)
        selected = st.selectbox('Explain category', ['Highest-scoring category'] + CLASSES)
        submit = st.form_submit_button('Analyze image')
    st.caption('Missing age uses the training-set median and a missing indicator when learned during training. '
               'Missing categories use a dedicated missing category; unseen categories encode as all zeros. '
               'These choices may change the output and cannot recover unavailable patient information.')
    if not submit:
        return
    if uploaded is None:
        st.error('Upload an image first.')
        return
    try:
        image = validate_image(uploaded.getvalue())
        row = pd.DataFrame([{'age': age if known_age else np.nan,
                             'sex': sex if sex != 'Not available' else np.nan,
                             'localization': location if location != 'Not available' else np.nan}])
        unavailable = row.columns[row.isna().any()].tolist()
        with st.spinner('Computing prediction and model explanations…'):
            result = predictor.predict(image, row)
            category = result['category']
            target = category if selected == 'Highest-scoring category' else selected
            x, z = predictor.inputs(image, row)
            cam = grad_cam(predictor.model, x, z, CLASSES.index(target))
            attribution = metadata_shapley(predictor.model, x, row, predictor.preprocessor,
                                          predictor.background, CLASSES.index(target))
        st.subheader(f'The model’s highest-scoring category is {DESCRIPTIONS[category]} ({category})')
        st.write(PLAIN_DESCRIPTIONS[category])
        st.caption(f'This describes a dataset category. [About this term on DermNet]({CATEGORY_SOURCES[category]}).')
        if unavailable:
            st.caption('Unavailable clinical fields: ' + ', '.join(unavailable) +
                       '. Their attributions reflect the model’s missing-value workflow, not observed patient details.')
        st.write('This is a comparison within the seven HAM10000 classes. Softmax scores are not calibrated probabilities '
                 'that a person has a disease; conditions outside these classes cannot be recognized reliably.')
        st.dataframe(pd.DataFrame({'Category': CLASSES, 'Description': [DESCRIPTIONS[c] for c in CLASSES],
                                  'Softmax score': [result['probabilities'][c] for c in CLASSES]}), hide_index=True)
        original, heat, overlay = st.columns(3)
        original.image(image, caption='Uploaded image')
        heat.image(cam, caption=f'Grad-CAM for {target}', clamp=True)
        rgb = np.asarray(image.resize((predictor.size, predictor.size))) / 255.
        colored = plt.get_cmap('jet')(cam)[..., :3]
        overlay.image(np.clip(.6 * rgb + .4 * colored, 0, 1), caption='Grad-CAM overlay')
        fig, ax = plt.subplots(figsize=(8, 3))
        values = attribution['values']
        ax.barh(attribution['features'], values, color=['#be123c' if v < 0 else '#0369a1' for v in values])
        ax.axvline(0, color='gray'); ax.set_xlabel(f'Contribution to {target} softmax score')
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        strongest = int(np.argmax(np.abs(values)))
        st.write(f'For {target}, {attribution["features"][strongest]} has the largest absolute metadata contribution '
                 f'({values[strongest]:+.4f}) relative to the training reference rows, with the image held fixed. '
                 f'Reference score {attribution["base_value"]:.4f} + contributions = {attribution["score"]:.4f}.')
        st.caption('Exact empirical interventional Shapley values use three raw feature groups and a sampled training background. '
                   'Positive values increase the selected score relative to that reference; negative values decrease it. '
                   'Grad-CAM shows positive class-associated activation and may be diffuse or zero. '
                   'Attributions describe model behavior, not medical causation or proof of correctness.')
    except Exception as exc:
        st.error(f'Unable to analyze this input: {exc}')
    st.caption('Privacy: this application does not deliberately save uploads. Run locally, avoid identifiable images, '
               'and review hosting/logging policies before deploying it.')


if __name__ == '__main__':
    main()
