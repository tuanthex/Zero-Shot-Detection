# SOTATEK AI Team - Home Assessment: Zero-Shot Pattern Detection in Technical Drawings

A high-performance, lightweight Zero-Shot Pattern Detection and Localization web application designed for engineering drawings (grayscale BOM drawings).

---

##  Key Features

*   **Zero-Shot Detection**: Locate any user-provided symbol pattern on a drawing without any retraining or fine-tuning.
*   **Dual Matching Engine**:
    1.  **Multi-Scale & Multi-Rotation NCC**: High-fidelity normalized cross-correlation optimized for line art.
    2.  **SIFT Homography DBSCAN Clustering**: Feature keypoint clustering for complex scale and perspective shifts.
*   **Auto-Crop Preprocessing**: Smart bounding box crop of user patterns to remove excessive background margins.
*   **Non-Maximum Suppression (NMS)**: Dynamic IoU & IoM filtering to handle nested/contained CAD boxes.
*   **Gradio Web Demo**: Clean user interface with adjustable parameters, tabular outputs, JSON coordinates, and preloaded interactive examples.

---

##  Installation

This project is built using Python 3.12 and managed with **`uv`** for lightning-fast dependency resolution.

### Prerequisites
Make sure you have python 3.12 and `uv` installed. If you do not have `uv` installed, install it via:
```powershell
pip install uv
```

### Install Dependencies
Run the following command to install all required dependencies (including `opencv-python`, `gradio`, `pandas`, `numpy`, and `scikit-learn`):
```bash
uv pip install -r requirements.txt
```
*(If you are running within the workspace directory, `uv` will automatically manage a local virtual environment for you).*

---

##  Running the Application

### 1. Launch the Gradio Web UI
Start the local Gradio server by running:
```bash
uv run python app.py
```
After launching, open your browser and navigate to:
 **[http://127.0.0.1:7860](http://127.0.0.1:7860)**

You can select any of the pre-loaded **example test cases** at the bottom of the page to evaluate the detector in one click.

### 2. Run the Accuracy Evaluator
To execute the automated precision & recall benchmark on the test dataset:
```bash
uv run python evaluate.py
```

---

##  Project Structure

```
baitest/
├── drawings/               # Original drawing images from SOTATEK GDrive
├── examples/               # SOTATEK GDrive examples & processed test cases
│   └── processed/          # Sliced query symbols and drawings for evaluation
├── assets/                 # Brand assets & logos
├── detector.py             # Core pattern detection matching class
├── app.py                  # Gradio Web UI application
├── evaluate.py             # Evaluation & accuracy benchmark script
├── DESIGN_SPEC.md          # Technical pipeline & engineering specification
├── requirements.txt        # Python package dependencies list
└── README.md               # User manual & quickstart guide
```
