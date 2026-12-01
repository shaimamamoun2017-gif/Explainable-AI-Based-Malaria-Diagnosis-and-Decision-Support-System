# Explainable AI-Based Malaria Diagnosis and Decision Support System

An image-based system that detects malaria parasites in blood smear cell images, **explains each prediction visually**, and turns the result into a **confidence-graded recommendation** for the clinician.

It combines three parts in one working tool:

1. **Classifier:** MobileNetV2 trained with transfer learning and fine-tuning on the NIH/NLM malaria cell image dataset.
2. **Explainability:** custom Grad-CAM and Grad-CAM++ implementations (built on TensorFlow's `GradientTape`) that show which regions of the cell drove the prediction.
3. **Decision support:** a Flask web application that returns the prediction, its Grad-CAM overlay and a rule-based recommendation on a single page.

> Graduation project, BSc in Information Technology, University of Khartoum, 2026.
> Authors: Reel Abd Elmoniem, Tagwa Amin, Shaima Mamoun.

> ⚠️ **Research prototype.** This system is a proof of concept. It is intended to assist, not replace, a qualified healthcare provider, and it has **not** been clinically validated.

---

## Results

Results reported in the graduation thesis, evaluated on a held-out test set of **2,756** images (1,378 per class) that the model never saw during training.

| Class | Images | Correct | Recall | Precision | F1-score |
|---|---|---|---|---|---|
| Parasitized | 1,378 | 1,303 | 94.6% | 97.7% | 96.1% |
| Uninfected | 1,378 | 1,348 | 97.8% | 94.7% | 96.3% |

| Overall | Result |
|---|---|
| Accuracy | **96.2%** (2,651 of 2,756 correct) |
| ROC-AUC | **0.9919** |

> **Note:** these are the figures from the original training run reported in the thesis. The notebook in this repository was retrained and re-run, and neural network training is not exactly reproducible, so its printed outputs differ slightly (about 95.9% accuracy and 0.992 AUC).

In the thesis, Grad-CAM and Grad-CAM++ heatmaps for ten test images (correctly classified parasitized and uninfected cells, plus misclassified cases) were reviewed by a senior laboratory specialist. In the correctly classified parasitized cells, the highlighted regions concentrated on the parasite.

---

## Repository contents

```
.
├── malaria-mobilenetv2-training.ipynb      # Model training, evaluation and explainability (Kaggle notebook)
└── Clinical Decision Support Web Application/
    ├── app.py                              # Flask application (upload, prediction, Grad-CAM, recommendation)
    ├── model/
    │   └── malaria_mobilenetv2_final.keras # Trained model (loaded once at startup)
    ├── templates/
    │   ├── index.html                      # Upload page
    │   └── result.html                     # Results page
    └── static/
        ├── uploads/                        # Uploaded images
        └── results/                        # Generated Grad-CAM overlays
```

| Item | What it does |
|---|---|
| `malaria-mobilenetv2-training.ipynb` | Splits the dataset 80/10/10, trains the model in two phases, evaluates it (classification report, confusion matrix, ROC curve and AUC), and generates Grad-CAM and Grad-CAM++ visualisations. |
| `app.py` | Loads the trained model, serves the two pages, and runs the full pipeline for each uploaded image. |
| `templates/` | The two HTML pages rendered by Flask. |
| `model/` | Holds the trained `.keras` file produced by the notebook. |

---

## How it works

**Training** (notebook)

- **Data:** NIH/NLM malaria cell images split 80/10/10 (22,046 train / 2,756 validation / 2,756 test) with class balance preserved. Training images are augmented (flip, rotation, zoom, brightness).
- **Model:** MobileNetV2 (ImageNet weights) with a new head: global average pooling, Dense(128, ReLU), Dropout(0.3), and a sigmoid output. Input size is 224×224.
- **Phase 1, feature extraction:** backbone frozen, Adam at 1e-3, up to 10 epochs.
- **Phase 2, fine-tuning:** last 30 backbone layers unfrozen, Adam at 1e-5, up to 15 epochs. The best validation accuracy in the original run was 0.966.

**Web application** (for every uploaded image)

1. Save the image under a unique filename.
2. Resize to 224×224 and normalise.
3. Predict the class and confidence.
4. Generate the Grad-CAM overlay.
5. Apply the rule-based recommendation.
6. Show the image, overlay, prediction and recommendation together.

The web application uses **Grad-CAM**. Grad-CAM++ is applied in the notebook only, as a cross-check during evaluation.

### Recommendation rules

| Prediction | Confidence | Recommendation |
|---|---|---|
| Parasitized | ≥ 90% | High confidence: immediate clinical review |
| Parasitized | 70% to 90% | Moderate confidence: confirmatory testing (RDT/PCR) |
| Parasitized | < 70% | Low confidence: manual microscopy review |
| Uninfected | ≥ 90% | High confidence: monitor if symptoms persist |
| Uninfected | < 90% | Moderate confidence: apply clinical judgement |

The thresholds are predefined and have **not** been clinically validated.

---

## Running the web application

### Requirements

- Python 3 (a version supported by your TensorFlow installation)
- The trained model file `malaria_mobilenetv2_final.keras` placed in the `model/` folder (see the layout above)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/shaimamamoun2017-gif/Explainable-AI-Based-Malaria-Diagnosis-and-Decision-Support-System.git
cd Explainable-AI-Based-Malaria-Diagnosis-and-Decision-Support-System/"Clinical Decision Support Web Application"

# 2. (Recommended) create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install flask tensorflow numpy pillow opencv-python matplotlib

# 4. Start the application
python app.py
```

Then open **http://127.0.0.1:5000** in your browser, upload a blood smear cell image, and view the result.

If `static/uploads` or `static/results` are missing (Git does not keep empty folders), the app creates them automatically on first run.

### Input notes

- Use **de-identified, single-cell, thin-film** images like those in the NIH/NLM dataset. The model was not trained on thick-film or full-field smear images.
- Images must have **three colour channels (RGB)**. A PNG with an extra transparency (alpha) channel causes an error on that request. Convert it to RGB or use JPG. The application keeps running after the error.
- Uploaded images and overlays are **not deleted automatically**.
- No patient-identifying information is requested or stored beyond the uploaded image file.

---

## Re-running the notebook

The notebook was developed on **Kaggle Notebooks**.

1. Create a new Kaggle notebook and import `malaria-mobilenetv2-training.ipynb`.
2. Under *Settings*, enable a **GPU accelerator** (the project used dual T4 GPUs).
3. Use *Add Data* to attach the dataset **"Cell Images for Detecting Malaria"** (NIH/NLM images).
4. Run the cells in order. The final model is saved as `malaria_mobilenetv2_final.keras`. Download it and place it in the web app's `model/` folder.

---

## Dataset

**NIH/NLM Malaria Cell Images:** 27,558 de-identified thin-blood-smear cell images, balanced between *Parasitized* and *Uninfected*, released by the U.S. National Library of Medicine for public research use. The dataset is not included in this repository.

---

## Limitations

- **Single dataset:** all results come from one benchmark dataset of thin-film cell images. Performance on other microscopes, stains and patient populations is unknown.
- **No clinical validation:** the web application was tested for correct functioning, not for usability with healthcare providers. A small set of eight thick-film images from laboratories in Port Sudan and Omdurman could not be used for evaluation because they are a different smear type and contain no uninfected samples.
- **Limited explainability comparison:** only gradient-based methods (Grad-CAM, Grad-CAM++) were used, with no comparison against LIME or SHAP.
- **Mislabelled images:** the NIH/NLM dataset is known to contain some mislabelled images.
- **Lightweight model:** training relied on a free Kaggle GPU, which limited hyperparameter tuning and the architectures that could be explored.

## Future work

- Validate on larger sets of labelled clinical images from Sudanese laboratories, including uninfected samples.
- Extend to full-field smear images, parasite species and life-cycle stage.
- Localise the parasite more finely and compare Grad-CAM with LIME and SHAP.
