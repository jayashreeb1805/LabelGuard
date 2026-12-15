"""
LabelGuard AI - Configuration Module
Defines project paths, Legal Metrology compliance rules, dataset metadata, and runtime settings.
"""

import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
LOGS_DIR = PROJECT_ROOT / "logs"
DATABASE_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATABASE_DIR / "labelguard.db"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

# Dataset Class Names (as indexed 0 to 8 in YOLO annotations)
CLASS_NAMES = [
    "CONSUMER_CARE",
    "COUNTRY_OF_ORIGIN",
    "EXPIRY_DATE",
    "GENERIC_NAME",
    "MANUFACTURER_DETAILS",
    "MANUFACTURING_DATE",
    "MRP_BLOCK",
    "NET_QUANTITY",
    "UNIT_SALE_PRICE",
]

CLASS_ID_TO_NAME = {i: name for i, name in enumerate(CLASS_NAMES)}
CLASS_NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

# Legal Metrology (Packaged Commodities) Rules, 2011 - Mandatory Declarations
MANDATORY_DECLARATIONS = {
    "GENERIC_NAME": {
        "rule_ref": "Rule 6(1)(a)",
        "description": "Common or generic name of the packaged commodity",
        "severity": "CRITICAL",
        "mandatory": True,
    },
    "NET_QUANTITY": {
        "rule_ref": "Rule 6(1)(b)",
        "description": "Net quantity in terms of standard unit of weight, measure, or number",
        "severity": "CRITICAL",
        "mandatory": True,
    },
    "MANUFACTURING_DATE": {
        "rule_ref": "Rule 6(1)(d)",
        "description": "Month and year of manufacture, packing, or pre-packing",
        "severity": "HIGH",
        "mandatory": True,
    },
    "EXPIRY_DATE": {
        "rule_ref": "Rule 6(1)(d) proviso",
        "description": "Best before / use by date (mandatory for perishable/food/cosmetic commodities)",
        "severity": "HIGH",
        "mandatory": False,  # Conditional depending on commodity perishability
    },
    "MRP_BLOCK": {
        "rule_ref": "Rule 6(1)(e)",
        "description": "Maximum Retail Price (inclusive of all taxes) with 'MRP Rs.' or '₹' prefix",
        "severity": "CRITICAL",
        "mandatory": True,
    },
    "UNIT_SALE_PRICE": {
        "rule_ref": "Rule 6(11) (2021 Amendment)",
        "description": "Unit sale price per g/ml/piece/metre for transparent price comparison",
        "severity": "HIGH",
        "mandatory": False,
    },
    "COUNTRY_OF_ORIGIN": {
        "rule_ref": "Rule 6(10)",
        "description": "Country of origin or manufacture for domestic and imported goods",
        "severity": "HIGH",
        "mandatory": True,
    },
    "MANUFACTURER_DETAILS": {
        "rule_ref": "Rule 6(1)(a)",
        "description": "Name and complete address of the manufacturer, packer, or importer",
        "severity": "CRITICAL",
        "mandatory": True,
    },
    "CONSUMER_CARE": {
        "rule_ref": "Rule 6(1)(n)",
        "description": "Name, address, phone number, and email of person or office for consumer grievances",
        "severity": "HIGH",
        "mandatory": True,
    },
}

# Product category -> required declaration names (keys from MANDATORY_DECLARATIONS).
# NOTE: Draft mapping — must be checked against the Legal Metrology (Packaged Commodities) Rules, 2011.
_BASE_REQUIRED_DECLARATIONS = [
    "GENERIC_NAME",
    "NET_QUANTITY",
    "MANUFACTURING_DATE",
    "MRP_BLOCK",
    "MANUFACTURER_DETAILS",
    "CONSUMER_CARE",
]

CATEGORY_RULES = {
    "Food": [*_BASE_REQUIRED_DECLARATIONS, "EXPIRY_DATE"],
    "Cosmetics/Drugs": [*_BASE_REQUIRED_DECLARATIONS, "EXPIRY_DATE"],
    "Electronics/Other": list(_BASE_REQUIRED_DECLARATIONS),
    "Imported goods": [*_BASE_REQUIRED_DECLARATIONS, "COUNTRY_OF_ORIGIN"],
}

# Model Settings
YOLO_MODEL_PATH = MODELS_DIR / "best.pt"
CONFIDENCE_THRESHOLD = float(os.environ.get("YOLO_CONF", 0.25))
IOU_THRESHOLD = float(os.environ.get("YOLO_IOU", 0.45))
IMAGE_SIZE = 512
YOLO_IMGSZ = 512

# Flask App Settings
FLASK_HOST = "127.0.0.1"
FLASK_PORT = int(os.environ.get("PORT", 5001))
FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "true").lower() in ("1", "true", "yes")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# Cross-Field Consistency Rules
PRICE_TOLERANCE = 0.05
LEGAL_QUANTITY_UNITS = ["g", "kg", "mg", "ml", "l", "L", "cm", "m", "N", "nos"]

# OCR Fuzzy Keyword Matching
FUZZY_ENABLED = True

# Skip full-image OCR fallback in /scan when all required declarations are already verified
SKIP_FALLBACK_WHEN_VERIFIED = True

# Image Quality Gate Thresholds (permissive initial defaults; tune via scripts/tune_quality.py)
# Minimum variance of Laplacian; lower values indicate a blurry image
BLUR_MIN = 30.0
# Acceptable mean grayscale brightness range (0-255); outside indicates too dark or too bright
BRIGHTNESS_MIN = 30.0
BRIGHTNESS_MAX = 230.0
# Grayscale intensity threshold (0-255) above which a pixel is considered near-white glare
GLARE_PIXEL_THRESHOLD = 245
# Maximum allowed percentage (0-100) of near-white pixels before flagging glare
GLARE_MAX_PCT = 25.0
# Minimum length in pixels for the shortest image dimension (width or height)
MIN_SIDE = 240


