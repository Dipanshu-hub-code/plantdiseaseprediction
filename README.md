# PlantGuard AI — Intelligent Plant Disease Detection System

AI-powered plant leaf disease screening using **PyTorch**, **MobileNetV2 transfer learning**, **Grad-CAM**, and **Streamlit**.

## Project Structure
- `src/data/prepare_dataset.py`: Dataset audit, corrupted-image filtering, and 70/15/15 train/val/test split.
- `src/models/model.py`: MobileNetV2 transfer learning architecture.
- `src/models/train.py`: Two-stage training (head warmup + fine-tuning) with checkpointing.
- `src/models/evaluate.py`: Held-out test evaluation, confusion matrix, and classification report.
- `src/inference/predict.py` & `disease_info.json`: Validated image prediction, top-3 classes, confidence threshold, and agricultural care info.
- `src/explainability/gradcam.py`: Approximate Grad-CAM heatmap & overlay generator.
- `app/streamlit_app.py`: Multi-page green-and-white Streamlit dashboard.

## Using the Full Kaggle PlantVillage Dataset
1. Download PlantVillage and extract its class folders into `dataset/raw/`.
2. Run:
   ```powershell
   .\.venv\Scripts\python.exe -m src.data.prepare_dataset
   .\.venv\Scripts\python.exe -m src.models.train
   .\.venv\Scripts\python.exe -m src.models.evaluate
   ```

## Running the Streamlit App
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```
