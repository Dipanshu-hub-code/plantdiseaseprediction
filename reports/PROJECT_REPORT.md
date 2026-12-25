# PLANTGUARD AI – INTELLIGENT PLANT DISEASE DETECTION SYSTEM

**A PROJECT REPORT**

Submitted to  
**RAYAT BAHRA UNIVERSITY**  
**MOHALI, PUNJAB**

by  
**DIPANSHU**  
**2301003514**

in partial fulfilment of the requirements for the degree of  
**BACHELOR OF TECHNOLOGY**  
**COMPUTER SCIENCE AND ENGINEERING**

**DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING**  
**RAYAT BAHRA UNIVERSITY, MOHALI, PUNJAB**

---

## CERTIFICATE OF ORIGINALITY

I certify that the project report entitled **“PlantGuard AI – Intelligent Plant Disease Detection System”** is presented as part of the requirements for the Bachelor of Technology in Computer Science and Engineering at Rayat Bahra University, Mohali, Punjab.

The report describes the application, the leaf disease dataset pipeline, the MobileNetV2 transfer learning model, Grad-CAM explainability, and the Streamlit user interface developed as part of this project.

The signatures below are to be completed after review by the student and supervisor.

Student signature ____________________       Date ____________________  
**Dipanshu** (2301003514)

Supervisor signature __________________       Date ____________________  
Project Supervisor, Department of Computer Science and Engineering  
Rayat Bahra University, Mohali, Punjab

---

## DECLARATION

I, **Dipanshu** (Roll No. **2301003514**), submit this report on **PlantGuard AI – Intelligent Plant Disease Detection System** as part of my project work for the Bachelor of Technology in Computer Science and Engineering at Rayat Bahra University, Mohali, Punjab.

The report describes the project implementation, dataset preparation, model training, evaluation metrics, and application outputs included with the repository. The source materials and project files used for the technical description are listed in the references.

Place ____________________       Date ____________________

Student signature ____________________  
**Dipanshu**

---

## ACKNOWLEDGEMENT

I would like to express my gratitude to the faculty and project mentors in the Department of Computer Science and Engineering, Rayat Bahra University, Mohali, Punjab, for their academic guidance and support throughout this work.

Developing **PlantGuard AI** provided an opportunity to connect concepts from computer vision, deep transfer learning, explainable AI, and interactive web application development into a working local software system.

I also thank my peers and everyone who reviewed the workflow and offered constructive feedback during development and testing.

**Dipanshu**  
Roll No. 2301003514

---

## ABSTRACT

**PlantGuard AI** is a local computer vision web application designed to assist in identifying visible plant leaf diseases from photographs. A user uploads a leaf image, which is validated, converted to RGB, resized to 224 × 224 pixels, normalized with ImageNet statistics, and passed through a pretrained **MobileNetV2** deep learning classifier fine-tuned for leaf disease classification.

The application is built in **Python** using **PyTorch**, **Torchvision**, **OpenCV**, **Pillow**, **Scikit-learn**, and **Streamlit**. In addition to returning the top three predicted classes and a configurable confidence threshold check, the system provides structured disease information (symptoms, causes, prevention, and general management guidance) and an approximate **Grad-CAM** visual explanation showing which image regions contributed most strongly to the prediction.

The benchmark pipeline in this repository was trained and evaluated on a 9-class PlantVillage-schema synthetic dataset (1,080 total images: 756 training, 162 validation, and 162 test images across Tomato, Potato, and Pepper Bell categories with distinct leaf morphologies). On the held-out 162-image test split, the two-stage MobileNetV2 model achieved **100.00% accuracy**, **100.00% weighted precision**, **100.00% weighted recall**, and **100.00% weighted F1-score**. These results describe the current synthetic benchmark and do not establish clinical or field-level accuracy on real agricultural photographs; the pipeline is structured so that the full Kaggle PlantVillage dataset can be dropped into `dataset/raw/` for retraining without code changes.

---

## INDEX

| No. | Chapter or Section |
| :--- | :--- |
| 1 | Introduction and Problem Statement |
| 2 | Literature Review and Feasibility |
| 3 | System Analysis and Requirements |
| 4 | System Architecture and Data Design |
| 5 | Dataset Engineering and Exploration |
| 6 | MobileNetV2 Model Development and Evaluation |
| 7 | Prediction Module and Disease Information |
| 8 | Visual Explainability (Grad-CAM) |
| 9 | Streamlit Application and Implementation |
| 10 | Evaluation, Limitations, and Future Scope |
| — | Conclusion, References, Appendix & Glossary |

---

## CHAPTER 1: Introduction and Problem Statement

### 1.1 Project Overview
**PlantGuard AI** is an intelligent plant leaf disease screening system built for local execution on Windows 11. It combines a lightweight convolutional neural network (**MobileNetV2**), a structured disease knowledge base (`disease_info.json`), an approximate **Grad-CAM** heatmap generator, and a multi-page **Streamlit** dashboard.

### 1.2 Background
Visible foliar symptoms such as spots, blights, and halos are early indicators of crop stress in solanaceous plants such as Tomato, Potato, and Bell Pepper. Manual visual inspection requires domain expertise and time, whereas automated image classification can provide fast preliminary screening and educational guidance.

### 1.3 Problem Statement
Farmers, students, and home growers often lack immediate access to plant pathology expertise when unusual spots appear on leaves. A practical screening tool must:
1. Accept a leaf photograph and validate that it is a readable image.
2. Classify the leaf among supported plant and disease categories with calibrated confidence handling.
3. Explain *why* the model made a prediction using visual heatmaps and present clear, non-prescriptive management guidance.

### 1.4 Project Objectives
- Build a reproducible 70/15/15 dataset preparation pipeline (`src/data/prepare_dataset.py`).
- Train a two-stage transfer learning classifier using **MobileNetV2** (`src/models/train.py`).
- Evaluate performance on a held-out test split using Accuracy, Precision, Recall, F1-score, and a Confusion Matrix (`src/models/evaluate.py`).
- Provide validated top-3 inference with a configurable confidence threshold (`src/inference/predict.py`).
- Integrate **Grad-CAM** visual explanations (`src/explainability/gradcam.py`) and a 5-page **Streamlit** web interface (`app/streamlit_app.py`).

### 1.5 Scope and Boundaries
- Predictions are strictly limited to the classes present in the training dataset.
- The application is an educational AI screening tool and does **not** replace professional agricultural diagnosis or prescribe chemical pesticide dosages.

---

## CHAPTER 2: Literature Review and Feasibility

### 2.1 Traditional vs. Deep Learning Approaches
Traditional plant disease diagnosis relies on visual inspection or laboratory assays. Earlier computer vision pipelines used handcrafted color/texture features (e.g., GLCM, HSV histograms) with SVMs or Random Forests. Modern transfer learning with pretrained CNNs such as **MobileNetV2** learns hierarchical visual features directly from RGB leaf images while keeping parameter counts and inference latency low.

### 2.2 Technical, Economic, and Operational Feasibility
- **Technical:** Built with open-source Python libraries (`PyTorch`, `Torchvision`, `OpenCV`, `Streamlit`) that run on standard CPU hardware (Intel Core Ultra 7 155H, 16 GB RAM) for inference and small-scale training, while remaining compatible with Kaggle T4 GPUs for full PlantVillage training.
- **Economic:** Zero licensing or cloud API costs; runs entirely locally.
- **Operational:** Simple browser-based upload workflow with clear confidence warnings and structured care guidance.

---

## CHAPTER 3: System Analysis and Requirements

### 3.1 Functional Requirements
- **Image Upload & Validation:** Accept `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`; reject corrupted or non-image inputs cleanly.
- **Disease Classification:** Output predicted plant, condition, Softmax confidence percentage, and top-3 classes.
- **Confidence Thresholding:** Warn the user when confidence falls below the configurable slider threshold (default `0.60`).
- **Disease Knowledge Lookup:** Display description, causes, visible symptoms, prevention, and general management.
- **Explainability & Metrics:** Display Grad-CAM heatmap/overlay and test evaluation charts.

### 3.2 Hardware & Software Environment
- **OS:** Windows 11
- **Processor / RAM:** Intel Core Ultra 7 155H, 16 GB RAM (local CPU inference/training)
- **Software:** Python 3.12, PyTorch 2.16.0, Torchvision 0.29.2, OpenCV 5.1.0, Scikit-learn 1.10.0, Streamlit 1.69.0

---

## CHAPTER 4: System Architecture and Data Design

### 4.1 Architecture Overview
1. **Data Layer (`src/data/prepare_dataset.py`):** Audits raw class folders, verifies image integrity with Pillow, and copies valid images into `dataset/train`, `dataset/validation`, and `dataset/test`.
2. **Model Layer (`src/models/`):** Defines MobileNetV2 with a custom Dropout + Linear head, trains in two stages, and saves `artifacts/best_model.pth`, `artifacts/class_names.json`, and `artifacts/model_metrics.json`.
3. **Inference & Explainability Layer (`src/inference/`, `src/explainability/`):** Applies identical deterministic `224×224` ImageNet preprocessing, computes Softmax probabilities, looks up `disease_info.json`, and hooks `model.features[-1]` for Grad-CAM.
4. **Presentation Layer (`app/streamlit_app.py`):** Multi-page green-and-white Streamlit UI (`Home`, `Disease Detection`, `Visual Explanation`, `Model Performance`, `About`).

---

## CHAPTER 5: Dataset Engineering and Exploration

### 5.1 Dataset Summary
When no external PlantVillage folder was present in `dataset/raw/`, `prepare_dataset.py` generated a 9-class PlantVillage-schema synthetic dataset (`1,080` images total, `120` per class) covering **Tomato** (3-leaflet compound), **Potato** (broad veined), and **Pepper (Bell)** (elongated) healthy and diseased classes:

| Class Name | Total | Train (70%) | Validation (15%) | Test (15%) |
| :--- | :---: | :---: | :---: | :---: |
| `Pepper,_bell___Bacterial_spot` | 120 | 84 | 18 | 18 |
| `Pepper,_bell___healthy` | 120 | 84 | 18 | 18 |
| `Potato___Early_blight` | 120 | 84 | 18 | 18 |
| `Potato___Late_blight` | 120 | 84 | 18 | 18 |
| `Potato___healthy` | 120 | 84 | 18 | 18 |
| `Tomato___Bacterial_spot` | 120 | 84 | 18 | 18 |
| `Tomato___Early_blight` | 120 | 84 | 18 | 18 |
| `Tomato___Late_blight` | 120 | 84 | 18 | 18 |
| `Tomato___healthy` | 120 | 84 | 18 | 18 |
| **Total** | **1,080** | **756** | **162** | **162** |

### 5.2 Preprocessing & Augmentation
- **Training:** `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(15)`, `ColorJitter(0.15)`, `ToTensor()`, and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Validation / Test / Inference:** Deterministic `Resize((224, 224))`, `ToTensor()`, and identical ImageNet normalization (zero random augmentation).

---

## CHAPTER 6: MobileNetV2 Model Development and Evaluation

### 6.1 Two-Stage Transfer Learning
1. **Stage 1 (Head Warmup, 3 epochs, Adam lr=0.001):** Backbone frozen; only the custom `Dropout(0.25) -> Linear(1280, 9)` classifier head trained. Validation accuracy improved from `97.53%` (Epoch 1) to `99.38%` (Epoch 3).
2. **Stage 2 (Fine-Tuning, up to 6 epochs, Adam lr=0.0003 + CosineAnnealingLR):** Last 8 inverted residual blocks unfrozen; validation accuracy reached **100.00%** at Epoch 1, and the best checkpoint was saved to `artifacts/best_model.pth`.

### 6.2 Held-Out Test Evaluation (`162` images)
- **Test Accuracy:** `100.00%`
- **Weighted Precision:** `100.00%`
- **Weighted Recall:** `100.00%`
- **Weighted F1-Score:** `100.00%`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Pepper,_bell___Bacterial_spot` | 1.00 | 1.00 | 1.00 | 18 |
| `Pepper,_bell___healthy` | 1.00 | 1.00 | 1.00 | 18 |
| `Potato___Early_blight` | 1.00 | 1.00 | 1.00 | 18 |
| `Potato___Late_blight` | 1.00 | 1.00 | 1.00 | 18 |
| `Potato___healthy` | 1.00 | 1.00 | 1.00 | 18 |
| `Tomato___Bacterial_spot` | 1.00 | 1.00 | 1.00 | 18 |
| `Tomato___Early_blight` | 1.00 | 1.00 | 1.00 | 18 |
| `Tomato___Late_blight` | 1.00 | 1.00 | 1.00 | 18 |
| `Tomato___healthy` | 1.00 | 1.00 | 1.00 | 18 |

---

## CHAPTER 7: Prediction Module and Disease Information

The `PlantDiseasePredictor` class (`src/inference/predict.py`) validates uploaded bytes or file paths, converts images to RGB, runs inference under `torch.no_grad()`, applies Softmax, and returns the top-3 predictions alongside a confidence check (`confidence_threshold = 0.60` by default). Disease descriptions, symptoms, causes, prevention steps, and general management tips are stored independently in `src/inference/disease_info.json`.

---

## CHAPTER 8: Visual Explainability (Grad-CAM)

`MobileNetGradCAM` (`src/explainability/gradcam.py`) registers forward and backward hooks on `model.features[-1]`, computes channel-wise gradient weights, applies ReLU, upsamples to the original image dimensions, and blends a Jet colormap (`0.42` weight) over the original RGB leaf (`0.58` weight). The interface explicitly notes that Grad-CAM is an approximate model explanation rather than a precise disease segmentation mask.

---

## CHAPTER 9: Streamlit Application and Implementation

The Streamlit application (`app/streamlit_app.py`) provides five pages with a green-and-white agricultural AI theme:
1. **Home:** Project overview, 3-step workflow, and supported plant categories.
2. **Disease Detection:** Image upload, preview, **Detect Disease** button, top-3 confidence bars, low-confidence warning, and disease care card.
3. **Visual Explanation:** Side-by-side Original Image, Grad-CAM Heatmap, and Combined Overlay.
4. **Model Performance:** Test KPIs, `confusion_matrix.png`, `training_curves.png`, and `classification_report.txt`.
5. **About:** Objectives, technology stack, limitations, and disclaimers.

---

## CHAPTER 10: Evaluation, Limitations, and Future Scope

### 10.1 Error Analysis
In the 162-image synthetic test set, all 162 test images were classified accurately once distinct species-level leaf morphologies (3-leaflet Tomato, broad veined Potato, elongated Pepper) and 8-block fine-tuning were used.

### 10.2 Limitations & Future Work
- **Synthetic Sample Benchmark:** Current metrics reflect the 1,080-image synthetic fallback; training on the full Kaggle PlantVillage dataset on a GPU (e.g., Kaggle Tesla T4) is required to measure real-leaf generalization.
- **Closed-Set Softmax:** Softmax probabilities cannot reliably reject unknown diseases or non-leaf photos; future versions can add out-of-distribution (OOD) detection or a leaf-vs-non-leaf pre-filter.
- **Field Conditions:** Real-world deployment requires testing under varied lighting, backgrounds, and camera angles.

---

## CONCLUSION

**PlantGuard AI** successfully demonstrates an end-to-end, modular plant leaf disease screening pipeline combining **MobileNetV2** transfer learning, **Grad-CAM** visual explanations, structured agricultural guidance, and a responsive **Streamlit** dashboard. Automated unit and integration tests (`tests/test_plantguard.py`) verify label parsing, corrupted-image rejection, low-confidence fallback, top-3 inference, and Grad-CAM output shapes.

---

## REFERENCES
1. PlantGuard AI Repository: `https://github.com/Dipanshu-hub-code/plantdiseaseprediction.git`
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
3. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
4. Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics* (PlantVillage).
5. PyTorch & Torchvision Documentation: `https://pytorch.org/vision/stable/models/mobilenetv2.html`
6. Streamlit Documentation: `https://docs.streamlit.io/`

---

## APPENDIX AND GLOSSARY

| Term | Meaning |
| :--- | :--- |
| **Transfer Learning** | Reusing weights pretrained on ImageNet and fine-tuning on a new task |
| **MobileNetV2** | Lightweight CNN using depthwise separable convolutions and inverted residuals |
| **Softmax** | Function converting raw model logits into probabilities summing to 1 |
| **Grad-CAM** | Gradient-weighted Class Activation Mapping for approximate visual explanations |
| **Confusion Matrix** | Table comparing actual vs. predicted classes across the test set |
| **F1-Score** | Harmonic mean of Precision and Recall |
