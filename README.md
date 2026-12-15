# LabelGuard AI 🛡️
### AI-Based Legal Metrology Compliance Checker for Packaged Products in India

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework](https://img.shields.io/badge/framework-Flask-black.svg)](https://flask.palletsprojects.com/)
[![Vision](https://img.shields.io/badge/YOLO-v8-orange.svg)](https://github.com/ultralytics/ultralytics)
[![OCR](https://img.shields.io/badge/OCR-EasyOCR-green.svg)](https://github.com/JaidedAI/EasyOCR)
[![Database](https://img.shields.io/badge/database-SQLite-blue.svg)](https://www.sqlite.org/)

---

## 📌 1. Project Overview & Context

In India, packaging of commercial goods is governed by the **Legal Metrology Act, 2009** and the **Legal Metrology (Packaged Commodities) Rules, 2011** (along with the 2021 amendments). 

Manufacturers, packers, and importers are legally mandated to display key consumer declarations on pre-packaged goods. Failure to do so attracts penalties, product recalls, or seizures by consumer affairs authorities.

**LabelGuard AI** is an automated compliance audit system that uses:
1. **Ultralytics YOLOv8** to locate and segment mandatory declaration bounding blocks on packaging.
2. **EasyOCR & OpenCV** to extract text from the detected declaration regions.
3. **Legal Metrology Rule Engine** to check mandatory presence, unit validity, and formatting.
4. **SQLite Database** to store tamper-evident audit records and scan histories.
5. **Flask Web Dashboard** providing a web interface for uploading images and viewing compliance audit reports.

---

## 🏷️ 2. The 9 Mandatory Legal Declarations

The dataset categorizes product labels into **9 distinct declaration classes**:

| ID | Class Name | Legal Reference | Description & Requirement |
|---|---|---|---|
| `0` | `CONSUMER_CARE` | Rule 6(1)(n) | Name, address, telephone number, and email of grievance redressal officer |
| `1` | `COUNTRY_OF_ORIGIN` | Rule 6(10) | Country where the commodity was manufactured or assembled |
| `2` | `EXPIRY_DATE` | Rule 6(1)(d) proviso | Best before / use by date (critical for food, beverages, cosmetics, and drugs) |
| `3` | `GENERIC_NAME` | Rule 6(1)(a) | Common or generic name of the packaged commodity |
| `4` | `MANUFACTURER_DETAILS`| Rule 6(1)(a) | Name and complete address of the manufacturer, packer, or importer |
| `5` | `MANUFACTURING_DATE` | Rule 6(1)(d) | Month and year in which commodity is manufactured, packed, or pre-packed |
| `6` | `MRP_BLOCK` | Rule 6(1)(e) | Maximum Retail Price inclusive of all taxes (`₹` / `Rs.` and numeric price) |
| `7` | `NET_QUANTITY` | Rule 6(1)(b) | Standard metric unit of weight, measure, or count (g, kg, ml, L, N) |
| `8` | `UNIT_SALE_PRICE` | Rule 6(11) (2021) | Unit sale price (e.g. ₹ per g, ₹ per ml) for consumer price transparency |

---

## 📊 3. Dataset Health & Inspection Report

The existing Roboflow YOLOv8 dataset was thoroughly inspected without modifying any raw files:

### Split & File Count Breakdown
- **Total Images:** 230 (100% `.jpg`)
- **Total Label Files:** 230 (100% `.txt`)
- **Image-to-Label Pairing:** **1:1 Perfect Match** (no orphaned images or orphaned labels)

| Split | Images | Label Files | Standard Bounding Boxes | Polygon Annotations | Total Instances |
|---|---|---|---|---|---|
| `train/` | 161 | 161 | 850 | 21 | 871 |
| `valid/` | 46 | 46 | 271 | 0 | 271 |
| `test/` | 23 | 23 | 138 | 0 | 138 |
| **Total** | **230** | **230** | **1,259** | **21** | **1,280** |

### Class Frequency Distribution
- `NET_QUANTITY`: 199 instances
- `MANUFACTURER_DETAILS`: 189 instances
- `MRP_BLOCK`: 175 instances
- `CONSUMER_CARE`: 171 instances
- `MANUFACTURING_DATE`: 165 instances
- `UNIT_SALE_PRICE`: 152 instances
- `EXPIRY_DATE`: 96 instances
- `GENERIC_NAME`: 95 instances
- `COUNTRY_OF_ORIGIN`: 38 instances

### ⚠️ Findings & Resolved Issues
1. **YAML Path Resolution Issue:**  
   In the original `data.yaml`, paths are written as:
   ```yaml
   train: ../train/images
   val: ../valid/images
   test: ../test/images
   ```
   When `data.yaml` is located at the project root `C:\LabelGaurdAI\data.yaml`, `../train/images` resolves to `C:\train\images`, which **does not exist** and causes YOLO training to crash.  
   **Resolution:** Created `data_corrected.yaml` with correct relative paths (`train/images`, `valid/images`, `test/images`), leaving the original `data.yaml` completely untouched.

2. **Mixed Polygon Annotations:**  
   21 annotations in 5 files under `train/labels/` use polygon coordinate format (more than 5 values) instead of standard 4-coordinate bounding boxes (`class xc yc w h`). The training pipeline and `dataset_validator.py` detect and handle these properly.

---

## 🗂️ 4. Clean Project Structure

```text
LabelGuardAI/
│
├── train/                        # Original Roboflow training split (161 images + 161 labels)
│   ├── images/
│   └── labels/
├── valid/                        # Original Roboflow validation split (46 images + 46 labels)
│   ├── images/
│   └── labels/
├── test/                         # Original Roboflow testing split (23 images + 23 labels)
│   ├── images/
│   └── labels/
├── data.yaml                     # Original Roboflow configuration (preserved untouched)
├── data_corrected.yaml           # Corrected YAML configuration for YOLOv8 training
├── README.dataset.txt            # Original Roboflow dataset notes
├── README.roboflow.txt           # Original Roboflow export info
│
├── config/                       # Central Project Configuration
│   ├── __init__.py
│   └── config.py                 # Paths, Legal Metrology rules, class names, thresholds
│
├── src/                          # Core Application Source Code
│   ├── __init__.py
│   ├── core/                     # AI & Rule Engine Models
│   │   ├── __init__.py
│   │   ├── detector.py           # Ultralytics YOLOv8 packaging detector wrapper
│   │   ├── ocr_engine.py         # EasyOCR & OpenCV text extraction pipeline
│   │   └── compliance_engine.py  # Legal Metrology (Rules, 2011) compliance verification
│   ├── database/                 # Audit History Database
│   │   ├── __init__.py
│   │   └── db.py                 # SQLite schema, connection management, audit logging
│   └── utils/                    # Helper Utilities
│       ├── __init__.py
│       ├── dataset_validator.py  # Dataset integrity, format checks, polygon conversion
│       └── image_utils.py        # OpenCV image loading, cropping, drawing detections
│
├── web/                          # Flask Web Application & User Interface
│   ├── app.py                    # Flask server, upload routes, audit endpoints
│   ├── templates/                # Jinja2 HTML Templates
│   │   ├── base.html             # Common layout, navbar, footer
│   │   ├── index.html            # Upload image dropzone, class checklist, scan action
│   │   ├── report.html           # Visual compliance report with annotated image
│   │   └── history.html          # SQLite audit trail of past scans
│   └── static/                   # Static UI Assets
│       └── css/
│           └── style.css         # Styling for badges, upload area, cards
│
├── scripts/                      # Executable CLI Scripts
│   ├── verify_dataset.py         # Standalone dataset verification command
│   ├── train_yolo.py             # Reproducible YOLOv8 training pipeline
│   └── evaluate_yolo.py          # Model evaluation script (mAP, Precision, Recall)
│
├── models/                       # Trained model weights directory
│   └── best.pt                   # (Generated after running train_yolo.py)
├── uploads/                      # Temporary storage for user-uploaded packaging images
├── data/                         # SQLite database storage (labelguard.db)
├── requirements.txt              # Project Python dependencies
└── README.md                     # Comprehensive project documentation
```

---

## 🔍 5. File & Folder Explanations

| Folder / File | Purpose |
|---|---|
| `train/`, `valid/`, `test/` | Original YOLO format datasets containing packaging images (`images/`) and normalized YOLO annotations (`labels/`). Kept 100% untouched. |
| `data_corrected.yaml` | Resolves the Roboflow relative path bug so YOLOv8 trains reliably from project root. |
| `config/config.py` | Central configuration defining all 9 classes, rule references under Legal Metrology Act, confidence thresholds, and directory paths. |
| `src/core/detector.py` | Wrapper for YOLOv8 model loading, inference, and bounding box coordinate extraction. |
| `src/core/ocr_engine.py` | EasyOCR text extractor with CLAHE contrast enhancement and bilateral filtering for curved packaging text. |
| `src/core/compliance_engine.py` | Logic engine checking presence of mandatory declarations, currency formatting, metric units, and date validity. |
| `src/database/db.py` | SQLite database manager saving scan timestamps, compliance scores, missing declarations, and audit logs. |
| `src/utils/dataset_validator.py` | Validates dataset health, pairing, class IDs, bounding box boundaries, and polygon detections. |
| `src/utils/image_utils.py` | Safe image loading/saving, cropping regions of interest (ROI), and drawing bounding box tags. |
| `web/app.py` | Flask backend serving the user interface, file upload handler, and report generation. |
| `scripts/verify_dataset.py` | Run anytime with `python scripts/verify_dataset.py` to inspect the dataset health. |
| `scripts/train_yolo.py` | Runs the actual YOLOv8 training on your hardware with checkpoints saved to `models/best.pt`. |
| `scripts/evaluate_yolo.py` | Calculates test set metrics: mAP@50, mAP@50-95, precision, and recall. |

---

## 🚀 6. Step-by-Step Setup Guide

### Step 1: Verify the Dataset
At any time, inspect the dataset by running:
```bash
python scripts/verify_dataset.py
```

### Step 2: Install Dependencies
Install all required libraries using `pip`:
```bash
pip install -r requirements.txt
```
> **Tip for NVIDIA GPU Users:** If you have an NVIDIA graphics card, install CUDA-accelerated PyTorch first for 10x faster training:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### Step 3: Train the YOLOv8 Detector
Train the packaging declaration detector:
```bash
# First run (baseline)
python scripts/train_yolo.py --epochs 30 --batch 4 --imgsz 640 --model yolov8n.pt

# Final run
python scripts/train_yolo.py --epochs 100 --batch 16 --imgsz 512 --model yolov8n.pt
```
*This downloads the base YOLOv8 nano model, fine-tunes it on the 9 legal metrology classes, and saves the best model to `models/best.pt`.*

### Step 4: Evaluate the Trained Model
Test the accuracy and calculate mAP metrics on the unseen test set:
```bash
python scripts/evaluate_yolo.py
```

### Step 5: Start the Flask Web Application
Launch the web interface:
```bash
python web/app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5001
```
- Upload any packaged product image (food, medicine, electronics, FMCG).
- LabelGuard AI detects declaration blocks, extracts text, assesses Legal Metrology compliance, and records the audit in SQLite!

---

## 🐳 7. Run with Docker

Build and start the containerized Flask + Gunicorn service from the repository root:
```bash
docker compose up --build
```
Once healthy, open your browser and navigate to:
```
http://localhost:5001
```
To stop the container (while preserving SQLite data, logs, and uploads in named volumes):
```bash
docker compose down
```

