# Bangla Handwritten Digit & Character Recognition (CNN + Data Augmentation)

A convolutional neural network that recognises handwritten Bangla digits and characters across the 84 classes of **BanglaLekha-Isolated**, with an ablation study evaluating data augmentation, in-depth error analysis, and an interactive Gradio demo.

---

## 1. Project Structure

| File | Purpose |
|---|---|
| [`common.py`](common.py) | Shared image preprocessing (contrast stretching, bbox cropping, square padding, stroke dilation) & Bengali font helper |
| [`prepare_data.py`](prepare_data.py) | Converts folder-per-class images into compressed 64×64 NumPy arrays with stratified train/val/test splits (70/15/15) |
| [`banglalekha_labels.json`](banglalekha_labels.json) | Complete Unicode mapping for the 84 classes of BanglaLekha-Isolated |
| [`model.py`](model.py) | 3-block CNN + BatchNormalization + character-preserving augmentation block + 2-layer Dense head |
| [`train.py`](train.py) | Model training (`--compare` trains with and without data augmentation for lab reports) |
| [`evaluate.py`](evaluate.py) | Comprehensive test evaluation (accuracy, top-3, per-class F1, confusion matrix, top confusions, misclassified samples) |
| [`app.py`](app.py) | Interactive Gradio demo: draw or upload any character, see live 64×64 preprocessed input, and get top-5 predictions |

## Deploy on Render

The repository includes a LiteRT model export for smaller hosting instances. Create a Python web service from this repository and set:

- **Build command:** `pip install -r requirements-render.txt`
- **Start command:** `python app.py --lite --model outputs/cnn_augmented.tflite`
- **Plan:** Free

The app listens on Render's `PORT` environment variable. The full Keras model remains available for local use with `python app.py`.

---

## 2. Dataset: BanglaLekha-Isolated (84 Classes)

The dataset is not included in this repository. Place it at `BanglaLekha-Isolated/Images/` (166,105 images total):
- **Folders 1–11:** 11 Vowels (স্বরবর্ণ: অ, আ, ই, ঈ, উ, ঊ, ঋ, এ, ঐ, ও, ঔ)
- **Folders 12–50:** 39 Consonants (ব্যঞ্জনবর্ণ: ক, খ, গ, ... ঁ)
- **Folders 51–60:** 10 Numerals (সংখ্যা: ০, ১, ২, ৩, ৪, ৫, ৬, ৭, ৮, ৯)
- **Folders 61–84:** 24 Compound Characters (যুক্তাক্ষর: ক্ষ, ব্দ, ঙ্গ, ... ণ্ঠ)

---

## 3. How to Achieve High Accuracy

### Why Was Initial Accuracy Low?
1. **Dataset Subsetting:** A quick smoke test only used 50 samples per class (only 35 training samples each for 84 classes). 35 samples per class cannot capture the variations of complex handwriting.
2. **Conv Spatial Dropout & Gaussian Noise:** Previously, pixel dropout inside conv maps severed thin handwriting strokes, while Gaussian noise corrupted the clean dark background.
3. **Training Length:** 5–6 epochs is insufficient for 84-class convergence from scratch.

### Recommended Training Runs:

#### Option A: High Accuracy Medium Training (~8-10 min on CPU)
Preprocesses 200 samples per class (16,800 images total) and trains for 20 epochs:
```bash
# 1. Preprocess 200 images per class:
python prepare_data.py --max-per-class 200

# 2. Train with data augmentation:
python train.py --epochs 20 --batch-size 64

# 3. Evaluate on test set:
python evaluate.py

# 4. Launch interactive demo:
python app.py
```

#### Option B: Full Dataset Run (>92–96% Accuracy)
Preprocesses all 166,105 images and runs comparison:
```bash
# 1. Preprocess entire dataset:
python prepare_data.py

# 2. Train comparison study (baseline vs. augmented):
python train.py --compare --epochs 30 --batch-size 128

# 3. Evaluate:
python evaluate.py --model outputs/cnn_augmented.keras

# 4. Launch demo:
python app.py --model outputs/cnn_augmented.keras
```
