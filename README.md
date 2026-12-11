# Cotton Leaf Disease Detection & Pesticide Recommendation

**Explainable AI-Based Cotton Leaf Disease Detection and Pesticide Recommendation System**
MCA Final-Year Project

---

## Quick Start (easiest)
**Windows:** double-click `START_HERE.bat`.
**macOS / Linux:** run `./start.sh`.
It creates a virtual environment, installs the packages, prepares the data, trains the model (first time only), evaluates it and opens the web app at http://localhost:8501. If a step fails, fix the error and run it again - finished steps are skipped. Run `python check_environment.py` at any time to diagnose problems.
(On the very first Streamlit start in a terminal it may ask for an e-mail - just press Enter.)

## 1. Project Overview
A web application where a registered user uploads a cotton leaf photo. A custom CNN predicts the disease and a confidence score, **Grad-CAM** shows which parts of the leaf influenced the prediction, and a **rule-based knowledge base** displays disease-specific treatment/pesticide information with precautions and sources.

## 2. Problem Statement
Cotton diseases such as bacterial blight, Fusarium wilt and leaf curl virus reduce yield and quality. Early, correct identification is difficult for farmers without expert access, and black-box AI predictions are hard to trust. This project provides an automatic diagnosis that also **explains** itself and links the result to treatment guidance.

## 3. Objectives
1. Classify cotton leaf images into four classes using a custom CNN.
2. Explain each prediction visually with Grad-CAM.
3. Provide disease-specific, source-referenced treatment information through a rule-based knowledge base (no second ML model).
4. Deliver everything through a simple, secure web interface (register / login / logout, SQLite).

## 4. Proposed System
Upload -> preprocessing -> CNN prediction -> Grad-CAM explanation -> knowledge-base lookup -> results page. Scope is deliberately limited: custom CNN, Grad-CAM, CSV rule base, Streamlit, SQLite. No pretrained backbones, no object detection, no fertilizer/soil/IoT modules.

## 5. System Architecture
```
 User (browser)
      |  register / login (SQLite: users, predictions)
      v
 Streamlit app (app.py)
      |
      +--> src/preprocessing.py   open -> RGB -> 224x224 -> /255
      +--> src/inference.py       custom CNN (models/cotton_disease_cnn.keras) -> class + confidence
      +--> src/gradcam.py         final conv block -> heatmap -> overlay
      +--> src/recommendation.py  get_recommendation(disease) <- data/pesticide_recommendations.csv
      +--> src/database.py        users (hashed passwords), prediction history
```

## 6. Dataset
The dataset is included in `data/cotton/` (one folder per class). `prepare_dataset.py` inspects it and writes `results/dataset_report.txt`: folder structure, images per class, file formats, corrupted/non-image files and exact duplicates (SHA-256).

**Actual inspection result for the included dataset**

| Class | Files | Valid unique | Exact duplicates removed | Corrupted |
|---|---|---|---|---|
| bacterial_blight | 448 | 432 | 16 | 0 |
| curl_virus | 418 | 380 | 38 | 0 |
| fussarium_wilt | 419 | 395 | 24 | 0 |
| healthy | 426 | 385 | 41 | 0 |
| **Total** | **1711** | **1592** | **119** | **0** |

Formats: JPG, PNG, plus one GIF and one WebP (converted to PNG during preparation).
Split (70/15/15, seed 42, per class): **train 1114 / validation 239 / test 239** images.
Exact duplicates are removed so identical images cannot appear in both training and test sets. Near-duplicates (e.g. re-cropped copies) are not detected.

## 7. Disease Classes
| Folder name | Displayed as |
|---|---|
| `bacterial_blight` | Bacterial Blight |
| `healthy` | Healthy |
| `fussarium_wilt` | Fusarium Wilt |
| `curl_virus` | Curl Virus |

The original folder spelling (`fussarium_wilt`) is kept as the label so it matches the dataset; only the displayed name is corrected.

## 8. Image Preprocessing
RGB, 224 x 224 (bilinear resize), EXIF orientation corrected, pixel values divided by 255 (range 0-1). The same functions (`src/preprocessing.py`) are used for dataset preparation, validation, testing, uploaded images and Grad-CAM. Training adds moderate augmentation to the **training set only**: horizontal flip, rotation of about +/-14 degrees, 10% zoom, 10% shift.

## 9. CNN Architecture
```
Input 224x224x3
Conv(32) -> BN -> ReLU -> MaxPool
Conv(64) -> BN -> ReLU -> MaxPool
Conv(128)-> BN -> ReLU -> MaxPool
Conv(256)-> BN -> ReLU            <- layer "relu4": used by Grad-CAM (28x28x256)
GlobalAveragePooling -> Dense(128, ReLU) -> Dropout(0.5) -> Dense(4, softmax)
```
3x3 kernels, `same` padding, trained from scratch (no pretrained weights).

## 10. Model Training
Adam (lr 1e-3), categorical cross-entropy, accuracy metric, batch 32, up to 50 epochs, class weights for imbalance, `ModelCheckpoint` (best validation loss), `EarlyStopping` (patience 10, restores best weights), `ReduceLROnPlateau`. Fixed seed 42. Outputs: `models/cotton_disease_cnn.keras`, `models/class_names.json`, `models/training_history.json`, `results/training_accuracy.png`, `results/training_loss.png`, `results/training_summary.json`.

## 11. Model Evaluation
`evaluate_model.py` evaluates on the untouched test split and writes `results/classification_report.txt` (accuracy, per-class and macro/weighted precision, recall, F1, confusion matrix), `results/confusion_matrix.png` and `results/test_metrics.json`. Report only the values these files contain.

## 12. Grad-CAM Explanation
For the predicted class, the gradient of its score is taken with respect to the feature maps of the final convolution block (`relu4`). Gradients are averaged per channel to get weights, the feature maps are combined with those weights, passed through ReLU and normalised to 0-1. The map is resized to the leaf image, coloured (jet) and blended with the original (alpha 0.4). Red/yellow = regions that increased the predicted class score. Grad-CAM shows what the model used, not proof that the model is right.

## 13. Pesticide Recommendation Approach
`data/pesticide_recommendations.csv` (columns: disease, treatment, pesticide_information, precautions, source) is queried by `get_recommendation(disease)` with the CNN's predicted class. The recommendation card uses generic names: *Trichoderma viride* as a preventive biological product for Fusarium wilt and *azadirachtin* as a whitefly-targeting product for cotton leaf curl virus (it does not cure the virus). Bacterial blight has no curative pesticide recommendation. No dosage, concentration, or application schedule is included; *Healthy* displays "None." These names are not brands or live market availability claims.
**Important:** verify the exact formulation's current cotton label and local advice with TNAU / ICAR-CICR or an authorized agricultural officer before use. The model classifies an image; it does not measure what percentage of a leaf or field is affected. The recommendation appears for a predicted disease class and is not triggered by a 40% severity estimate.

## 14. Database
SQLite, auto-created at `database/app.db`.
- `users(id, name, username, password_hash, created_at)` - passwords hashed with salted PBKDF2-HMAC-SHA256 (600,000 iterations), never stored in plain text.
- `predictions(id, user_id, filename, disease, confidence, created_at)` - per-user history.
The ML model is stored on disk in `models/`, not in the database.

## 15. Web Application
Streamlit with a custom colourful theme (gradient header, per-disease colours, confidence bars, colour-coded recommendation cards). Register / Login / Logout; upload (JPG, JPEG, PNG); prediction with confidence and probability chart; Original / Grad-CAM heatmap / overlay; recommendation section (treatment, pesticide information, precautions, source); healthy-leaf status; disclaimer; recent-prediction history in the sidebar. Friendly errors for missing model, invalid/corrupted image, Grad-CAM failure, missing recommendation and database errors.

## 16. Project Structure
```
cotton_leaf_disease_project/
├── app.py                      Streamlit web app
├── START_HERE.bat / start.sh   one-click setup + run (Windows / macOS-Linux)
├── run_all.py                  runs every step in order, skipping finished ones
├── check_environment.py        diagnoses Python / package / dataset problems
├── prepare_dataset.py          dataset inspection + 70/15/15 split
├── train_model.py              train the CNN
├── evaluate_model.py           test-set evaluation
├── sample_predictions.py       predict + Grad-CAM on one test image per class
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── cotton/                 <- put the original dataset here
│   ├── split/                  (generated) train / val / test
│   └── pesticide_recommendations.csv
├── models/                     cotton_disease_cnn.keras, class_names.json (generated)
├── results/                    reports and plots (generated)
├── database/                   app.db (generated)
├── src/
│   ├── __init__.py
│   ├── config.py  preprocessing.py  model.py  data_loader.py
│   ├── dataset_utils.py  inference.py  gradcam.py  ui.py
│   ├── recommendation.py  database.py
└── tests/test_pipeline.py
```

## 17. Installation
Python 3.10-3.12 is recommended (TensorFlow support varies for newer versions).
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
The dataset is already in `data/cotton/`. To use a different one, replace the class folders there or run `python prepare_dataset.py --zip your_dataset.zip --force`.

## 18. Training Command
```bash
python prepare_dataset.py        # inspect dataset + create data/split (add --force to rebuild)
python train_model.py
```
CPU training can take a long time; a GPU or Google Colab speeds it up considerably. `python train_model.py --epochs 30` shortens the run.

## 19. Evaluation Command
```bash
python evaluate_model.py
python sample_predictions.py     # one test image per class: prediction + Grad-CAM + recommendation
```

## 20. Running Streamlit
```bash
streamlit run app.py
```
Open http://localhost:8501.

## 21. Example Workflow
Register -> Login -> upload a cotton leaf image -> preprocessing -> CNN prediction (disease + confidence) -> Grad-CAM (original, heatmap, overlay) -> knowledge-base lookup -> treatment/pesticide information, precautions, source -> disclaimer.

**Automated tests** (no dataset needed; TensorFlow tests are skipped if TF is missing):
```bash
python -m unittest discover -s tests -t . -v
```
**Manual UI checklist:** register (also try a duplicate and a short password) -> wrong-password login -> correct login -> upload one image of each class -> confirm prediction, three Grad-CAM images and recommendation appear -> upload a non-image renamed to .jpg (expect a friendly error) -> logout.

## 22. Limitations
- Only recognises the four trained classes; any other image is still assigned to one of them.
- Accuracy depends on the dataset (background, lighting, camera). Field images may behave differently from the training images.
- Exact-duplicate removal does not catch near-duplicates, which can inflate test accuracy.
- Grad-CAM is an approximate explanation, not proof of correctness.
- The knowledge base is small, general and sourced largely from non-Indian extension material; it contains no dosages by design.
- Passwords: no email verification, lockout or password reset.

## 23. Future Enhancements
Region-specific advisories (local language), disease severity estimation, more diseases and pests, mobile app, model quantisation for offline use, password reset / roles.

## 24. Disclaimer
This system is intended for academic decision-support purposes. Verify current agricultural recommendations and pesticide product labels with authorized agricultural experts before application.
