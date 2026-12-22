# Multimodal Explainable AI for Skin Disease Diagnosis

Executable research pipeline: EfficientNet-B0/B2 image encoder, clinical MLP,
concatenation fusion, seven-class head, image-only and metadata-only baselines,
Grad-CAM, exact clinical Shapley values, and a local Streamlit interface.

**Research and education only.** This is not a medical device or a diagnostic
service. Never make treatment decisions from these predictions.

## Measured run (19 November 2026)

The original 10,015-image Kaggle release was downloaded and audited locally.
The fixed lesion-disjoint split contains 6,380 train, 1,621 validation, and 2,014
test images. All three models were actually trained on the RTX 3050 Laptop GPU.

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| Image-only | 83.96% | 0.7079 |
| Metadata-only | 58.24% | 0.2500 |
| Multimodal | 82.57% | 0.6850 |

**The 90% target was not reached.** Validation selected the multimodal epoch-20
checkpoint; it did not outperform image-only on this test set. Dermatofibroma
recall was 31.82% and melanoma recall was 67.12%. See the complete
[results](outputs/run/evaluation/results.md),
[error investigation](outputs/run/evaluation/analysis.md), and
[verification record](outputs/verification.json). The final sequential test suite
passed all 13 tests; browser upload and missing-metadata explanations were also
verified. The standalone Kaggle notebook was syntax-checked, not run on Kaggle.

## Setup (Windows PowerShell, Python 3.11 or 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Use a compatible CUDA-enabled PyTorch/torchvision pair from the official
[PyTorch installer](https://pytorch.org/get-started/locally/) for GPU training.
The default pip wheel may be CPU-only. Check rather than assume:

```powershell
.\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The CUDA build used for this Windows RTX 3050 environment can be installed with:

```powershell
.\.venv\Scripts\python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

Linux/Kaggle equivalents use `python` instead of `.\.venv\Scripts\python`.
`requirements-lock.txt`, when present, records the exact locally tested environment;
`requirements.txt` pins the core libraries. A matching CUDA build can replace the
same base PyTorch/torchvision versions.

## Obtain and audit HAM10000

```powershell
.\.venv\Scripts\python download_data.py --destination data/HAM10000
```

This downloads the public Kaggle archive (about 5.6 GB; extraction needs additional
space). If Kaggle requires authentication or network access fails, download from
[Kaggle HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
yourself and extract into `data/HAM10000`. Do not use the small flattened CSV images.
Expected tree:

```text
data/HAM10000/
  HAM10000_metadata.csv
  HAM10000_images_part_1/*.jpg
  HAM10000_images_part_2/*.jpg
```

Images are searched recursively. Keep only one copy of each image ID. The
[ISIC collection](https://api.isic-archive.com/collections/212/) can evolve; its
current count is not necessarily the original 10,015-image benchmark. Audit
reports actual counts and a release-size mismatch instead of inventing rows.
Respect the dataset's license and original attribution: Tschandl, Rosendahl &
Kittler, *Scientific Data* 5, 180161 (2018), DOI: 10.1038/sdata.2018.161.

```powershell
.\.venv\Scripts\python train.py --data data/HAM10000 --output outputs/audit --audit-only
```

The audit checks required columns, labels, IDs, duplicate rows, missing clinical
values, class counts, file presence, valid image decoding, dimensions, and exact
RGB pixel hashes. It rejects conflicting labels on identical images and unions
lesion groups containing identical pixels. It reports rather than imputes missing
targets/identifiers. Exact hashes do not detect near-duplicates; independent
patient/site evaluation remains necessary. HAM10000 patient IDs are unavailable
in the expected schema, so lesion grouping cannot promise patient independence.

## Train reproducible baselines and fusion model

If the delivered ZIP already contains `outputs/run/multimodal/best.pth`, you can
skip training and launch the app immediately. Preserve that evaluated run. To
reproduce training in a fresh directory, replace `outputs/run` below with
`outputs/reproduction` in both training and evaluation commands, and select that
folder in the app sidebar. Reproducing a fixed experiment is distinct from tuning
against already observed test scores.

```powershell
.\.venv\Scripts\python train.py --data data/HAM10000 --output outputs/run --epochs 30 --batch-size 8
```

This trains image-only, metadata-only, and multimodal models on identical splits.
Five-fold stratified group splitting fixes approximately 20% test and 16%
validation; group sizes can change these proportions. Every split must contain
all seven classes. The label order is `akiec,bcc,bkl,df,mel,nv,vasc`.
Only age, sex, and localization enter preprocessing: never diagnosis, lesion ID,
or image ID. Median age imputation, optional age-missing indicator, scaling and
categorical encoding are fitted on training only. All-missing age falls back to
zero with a missing indicator; this is an explicit preprocessing convention,
not an invented observed age. Sex/location missing values use `missing`; unseen
categories use all-zero one-hot vectors. This may produce unreliable outputs
for inputs absent in training.

Image preprocessing: EXIF transpose, RGB conversion, resize to configured square
size, ImageNet normalization. Training alone adds flips, rotation and color jitter.
AdamW, class-weighted cross-entropy, validation macro-F1 scheduling/early stopping,
gradient clipping, and automatic CUDA mixed precision are implemented. No test
loader is created by training. Resume includes optimizer, scheduler, scaler,
history, and RNG states. Use `--workers 0` for the closest reproducibility;
hardware/kernel differences may still affect results.

```powershell
.\.venv\Scripts\python train.py --data data/HAM10000 --output outputs/run --epochs 50 --batch-size 8 --resume
```

Resume accepts only the same data fingerprint/configuration (epochs may increase).
To explore B2 or other hyperparameters use a new output directory and compare
validation macro-F1 **before any test evaluation**:

```powershell
.\.venv\Scripts\python train.py --data data/HAM10000 --output outputs/b2 --backbone b2 --size 260 --batch-size 4
```

B0 is the default for 4 GB VRAM. On CUDA OOM reduce batch size to 4 or 2, retain
224px, close other GPU applications, and retry with a fresh run (or matching
resume configuration). This implementation fine-tunes all layers; actual runtime
depends on device, storage and number of epochs. CPU is supported but slow.
Pretrained ImageNet weights download through torchvision into `.cache/torch`
(or the cache specified by `TORCH_HOME`).
On failure training stops with instructions. Cache the weights on an internet
enabled machine and copy the torch hub checkpoint cache to the offline machine,
or explicitly use `--allow-random` to permit a reported fallback. `--no-pretrained`
deliberately disables transfer learning for pipeline tests; it is not a strong baseline.
Record `initialization` in each checkpoint when reporting results.

## Evaluate once

```powershell
.\.venv\Scripts\python evaluate.py --run outputs/run --batch-size 8
```

Selection is frozen by validation macro-F1 before this command. Evaluation checks
split disjointness and test image hashes, compares all trained variants on the
same test set, and writes `evaluation/comparison.csv`, `summary.json`, and per-model
metrics, predictions, confusion matrices, one-vs-rest ROC curves, and reliability
plots. Metrics include accuracy, macro precision/recall/F1, per-class metrics,
ROC-AUC where defined, multiclass Brier score, and ten-bin calibration error.
Confidence is analyzed, not automatically calibrated. To avoid accidental test
reuse, an evaluation directory blocks re-evaluation and subsequent training of
that run. An interrupted evaluation leaves that directory as an explicit audit
marker; investigate before manually removing it to recover. Copying directories
can bypass this safeguard and does not make test tuning valid.

**90% is an aspiration, not a guaranteed result.** Report the measured result.
If accuracy falls short, investigate minority-class recall, imbalance, lesion
grouping versus leaky image splits, image quality and metadata coverage on
validation. Do not adjust hyperparameters after reading test scores and call
the same test set untouched. Obtain a new external cohort for further assessment.

## Run the application and upload a personal image

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Enter
your training run directory in the sidebar, upload a JPEG/PNG, optionally enter
age/sex/location, choose an explanation class, and click **Analyze image**.
The UI uses the multimodal checkpoint even if a baseline won validation selection.
It displays all seven scores, category descriptions, original image, heatmap,
overlay, signed metadata contributions and uncertainty language. Without genuine
trained artifacts it displays setup instructions instead of fabricated predictions.
Uploads must be 32–8192px per side, at most 32 megapixels and 20 MB; file contents
are decoded and checked. Unexpected errors are displayed without a server crash.

For command-line inference and an exported JSON/PNG report:

```powershell
.\.venv\Scripts\python predict.py --image path/to/lesion.jpg --age 50 --sex female --localization back --output outputs/prediction
```

Omit unknown clinical fields. `--explain-class mel` explains a chosen category.
This export intentionally writes the supplied metadata and an image preview to
the chosen output folder; keep that folder private when using personal images.

### What the explanations mean

Grad-CAM uses gradients of the selected class **logit through the actual fusion
model** at the image encoder's final feature block. Positive activations are
resized to the inference resolution; a flat/zero map is possible.

Clinical explanations implement the exact Shapley formula for three raw feature
players (8 coalitions). The value of a coalition is the selected full-model
softmax score averaged over up to 32 stored joint training rows, substituting the
query features in that coalition and holding the uploaded image fixed. All
one-hot columns for each categorical feature move together. Signed contributions
sum to query score minus background score. This is empirical interventional SHAP,
implemented directly instead of approximated perturbation importance. It is
neither causal nor conditional SHAP; combinations can depart from realistic
clinical correlations. Background sampling affects the reference. The SHAP
package is available in dependencies; the exact enumerator does not need its API.

### Limitations and privacy

Only seven pigmented-lesion categories are covered. Smartphones, lighting changes,
other conditions, different skin tones and patient populations can be outside the
training distribution. Dataset bias, severe class imbalance and false negatives
limit safety. Softmax values are not personal disease probabilities; a high score
and plausible heatmap cannot establish correctness. Attributions describe model
behavior rather than medical causation. Seek professional assessment for concerning
lesions regardless of predicted class. Do not infer treatment recommendations.
The local app does not intentionally save uploaded images; hosting infrastructure
and logs have their own privacy behavior. Avoid identifiable images and do not
load untrusted `.pth`/joblib files (pickle can execute code).

## Tests, Kaggle and delivered files

```powershell
.\.venv\Scripts\python -m pytest -q
```

Tests use clearly synthetic images and temporary random weights to check code,
not disease performance. They cover preprocessing leakage/missing/unseen values,
all branch shapes, Grad-CAM sizes, Shapley additivity, image validation, grouped
splits, checkpoint roundtrip, training/evaluation smoke execution and app startup.
See `outputs/verification.json` for checks actually executed in this environment.
On Windows, run the test suite after training finishes. Several concurrent CUDA
PyTorch processes can exceed the system commit/paging limit even when VRAM is
available (`WinError 1455`). Use the default `--workers 0` on memory-constrained
machines and close extra project processes before retrying; no system setting
changes are required by this project.

Open `notebooks/multimodal_skin_diagnosis.ipynb` on Kaggle, attach the HAM10000
dataset, and enable a GPU and internet for pretrained weights. The notebook
embeds the source files; no separate source upload is required. Adjust `DATA`
if Kaggle mounts the attached dataset at a different path.
The notebook runs audit, training, evaluation, plots and example inference;
outputs live under `/kaggle/working/skin-project/outputs/run`. Smartphone upload
is provided by local Streamlit after downloading trained outputs.

Source files separate dataset checks, preprocessing, model, training, evaluation,
explanation and inference. Training produces the fitted preprocessor, real
training background, class map, environment versions, protocol, split manifests,
per-model best/last checkpoints and history/curve plots. These artifacts are only
produced by actual successful training. No untrained weights are delivered as
a trained model. `outputs/status.json` records the current training/result status.
`python build_deliverables.py` refreshes the notebook and project ZIP. The ZIP
includes completed best checkpoints and run artifacts when available, with raw
images and large `last.pth` optimizer/resume copies excluded. The local `last.pth`
files remain available for resuming interrupted training.

Category descriptions are short paraphrases of DermNet's educational definitions:
[actinic keratosis](https://dermnetnz.org/topics/actinic-keratosis),
[Bowen disease](https://dermnetnz.org/topics/intraepidermal-squamous-cell-carcinoma),
[basal cell carcinoma](https://dermnetnz.org/topics/basal-cell-carcinoma),
[benign keratoses](https://dermnetnz.org/topics/seborrhoeic-keratosis),
[dermatofibroma](https://dermnetnz.org/topics/dermatofibroma),
[melanoma](https://dermnetnz.org/topics/melanoma),
[moles](https://dermnetnz.org/topics/melanocytic-naevus), and
[vascular lesions](https://dermnetnz.org/topics/vascular-proliferations-and-abnormalities-of-blood-vessels).
These definitions describe dataset labels and do not establish the diagnosis of
an uploaded lesion.
