"""
scan_and_detect.py - YOLOv8-based product detection system

Uses YOLOv8 to detect and classify products instead of ORB feature matching.
Much more robust to lighting, angles, and background conditions.
"""

import cv2
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from ultralytics import YOLO

# Configuration
MODEL_PATH = "best_product_model.pt"
PRODUCTS_CSV = "products.csv"
RECEIPT_DIR = "receipt"
CONFIDENCE_THRESHOLD = 0.45  # Increased for better accuracy with multiple products (filters weak detections)
CONFIDENCE_THRESHOLD_YOLO = 0.40  # YOLO inference confidence (pre-filter in model)
NMS_THRESHOLD = 0.45  # Non-Maximum Suppression (more aggressive to remove duplicates)
VAT_RATE = 0.20
MAX_DETECTIONS = 50
NUM_WORKER_THREADS = 4
DEBUG_MODE = True  # Enable debug output to see confidence scores

class ProductDetector:
    """Product detection using YOLOv8 classifier."""
    
    def __init__(self):
        """Initialize detector with YOLOv8 model."""
        self.model = None
        self.products_df = None
        self.name_to_id_map = {}
        self.class_names = {}
        self.detection_history = []  # Track detections across frames for stability
        
        self.load_model()
        self.load_products()
    
    def load_model(self):
        """Load trained YOLOv8 model."""
        print(f"Loading YOLOv8 model from '{MODEL_PATH}'...")
        try:
            if not Path(MODEL_PATH).exists():
                print(f"Error: '{MODEL_PATH}' not found!")
                print("Please run: python train_yolo.py first")
                raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found")
            
            self.model = YOLO(MODEL_PATH)
            print("✓ Model loaded successfully")
            
            # Get class names from model
            if hasattr(self.model, 'names'):
                self.class_names = self.model.names
                print(f"✓ Loaded {len(self.class_names)} product classes")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def load_products(self):
        """Load product information from CSV."""
        print(f"Loading products from '{PRODUCTS_CSV}'...")
        try:
            # Try different encodings
            try:
                self.products_df = pd.read_csv(PRODUCTS_CSV, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    self.products_df = pd.read_csv(PRODUCTS_CSV, encoding='latin-1')
                except:
                    self.products_df = pd.read_csv(PRODUCTS_CSV, encoding='cp1252')
            
            # Ensure required columns exist
            required_cols = ['product_id', 'name', 'category']
            if not all(col in self.products_df.columns for col in required_cols):
                raise ValueError(f"CSV must contain columns: {required_cols}")
            
            # Handle price column
            if 'price_excl_vat' in self.products_df.columns:
                price_col = 'price_excl_vat'
            elif 'price' in self.products_df.columns:
                price_col = 'price'
            else:
                raise ValueError("CSV must contain either 'price' or 'price_excl_vat' column")
            
            self.products_df['price'] = pd.to_numeric(self.products_df[price_col], errors='coerce')
            
            # Create mapping from product name to ID
            self.name_to_id_map = {}
            for _, row in self.products_df.iterrows():
                self.name_to_id_map[row['name']] = row['product_id']
            
            print(f"✓ Loaded {len(self.products_df)} products")
        except Exception as e:
            print(f"Error loading products: {e}")
            raise
    
    def detect_products(self, image):
        """
        Detect and classify ALL products in image.
        Uses the full image for better detection and merges overlapping detections.
        """
        h, w = image.shape[:2]
        
        print(f"Analyzing image with YOLOv8...")
        print(f"Image size: {w}x{h}")
        
        detections = []
        
        try:
            # Run detection on full image with proper confidence thresholds and NMS
            results = self.model.predict(
                source=image, 
                conf=CONFIDENCE_THRESHOLD_YOLO,  # Use higher confidence filter at YOLO inference
                iou=NMS_THRESHOLD,  # Apply Non-Maximum Suppression with aggressive threshold
                verbose=False
            )
            
            if len(results) == 0:
                if DEBUG_MODE:
                    print("❌ No detection results")
                return []
            
            result = results[0]
            raw_detections = []
            
            # Check if it's a detection or classification model
            if hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > 0:
                # Detection model (has bounding boxes)
                print(f"✓ Detection model with {len(result.boxes)} detections")
                
                for box in result.boxes:
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]
                    
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    bbox = (int(x1), int(y1), int(x2), int(y2))
                    
                    if DEBUG_MODE:
                        print(f"  ✓ {class_name}: confidence {conf*100:.1f}%, bbox {int(x2-x1)}x{int(y2-y1)}")
                    
                    if conf > 0.02:  # Very low threshold to catch all detections for spatial clustering
                        raw_detections.append({
                            'product': class_name,
                            'confidence': conf,
                            'bbox': bbox,
                            'x1': int(x1), 'y1': int(y1), 'x2': int(x2), 'y2': int(y2)
                        })
            
            elif hasattr(result, 'probs') and result.probs is not None:
                # Classification model (no boxes, just class probabilities)
                print(f"✓ Classification model")
                
                # Get top-5 predictions
                top5_classes = result.probs.top5
                top5_confs = result.probs.top5conf
                
                if DEBUG_MODE:
                    print(f"Top predictions:")
                    for cls_id, conf in zip(top5_classes, top5_confs):
                        class_name = result.names[cls_id]
                        print(f"  {class_name}: {conf*100:.1f}%")
                
                # Use only the top prediction with high confidence
                if len(top5_classes) > 0:
                    class_id = top5_classes[0]
                    confidence = float(top5_confs[0])
                    class_name = result.names[class_id]
                    
                    # Create a dummy bbox for the entire image
                    bbox = (0, 0, w, h)
                    
                    if confidence > 0.15:
                        detections.append((class_name, bbox, confidence))
                
                return detections
            
            else:
                print("⚠️  Unknown model output format")
            
            # Pre-filter: use initial YOLO threshold
            filtered_raw = [det for det in raw_detections if det['confidence'] > (CONFIDENCE_THRESHOLD_YOLO * 0.9)]
            
            # Apply spatial clustering (groups by location, not by confidence)
            if filtered_raw:
                clustered = self._spatial_clustering(filtered_raw)
                
                if DEBUG_MODE:
                    print(f"\nAfter spatial clustering: {len(clustered)} detection(s)")
                
                # Filter by confidence and convert to output format
                for det in clustered:
                    if det['confidence'] > CONFIDENCE_THRESHOLD:  # Keep products above threshold confidence after clustering
                        detections.append((det['product'], det['bbox'], det['confidence']))
        
        except Exception as e:
            print(f"Error during detection: {e}")
            import traceback
            traceback.print_exc()
        
        if len(detections) == 0:
            if DEBUG_MODE:
                print("❌ No products detected (after filtering by confidence)")
            else:
                print("No products detected")
            return []
        
        if DEBUG_MODE:
            print(f"✓ Detected {len(detections)} unique product(s)")
        
        return detections
    
    def stabilize_detections(self, detections, history_size=3):
        """
        Stabilize detections across frames by checking consistency.
        Only keep products detected consistently across multiple frames.
        This prevents false positives and wrong product detection.
        """
        self.detection_history.append(set(det[0] for det in detections))
        
        # Keep only recent history
        if len(self.detection_history) > history_size:
            self.detection_history.pop(0)
        
        # If we have less than 2 frames, return detections as-is
        if len(self.detection_history) < 2:
            return detections
        
        # Find products detected in most recent frames (confidence through consistency)
        # Need to appear in at least the last 2 frames
        stable_products = set()
        if len(self.detection_history) >= 2:
            # Product must be in the last 2 frames
            for product in self.detection_history[-1]:
                if product in self.detection_history[-2]:
                    stable_products.add(product)
        
        # Filter detections to only include stable products
        stable_detections = [det for det in detections if det[0] in stable_products]
        
        if DEBUG_MODE and stable_detections:
            print(f"  [Stabilized] {len(stable_detections)} products confirmed across frames")
        
        return stable_detections
    
    def _spatial_clustering(self, detections):
        """
        Group detections by spatial location (IoU-based clustering).
        Boxes that overlap significantly are grouped together.
        For each cluster, keep only the highest confidence detection.
        This handles both duplicate detections and conflicting product predictions.
        """
        if not detections:
            return []
        
        # Sort by confidence descending
        sorted_dets = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        clusters = []
        used = set()
        iou_threshold_duplicate = 0.65  # Very high overlap (65%+) = likely duplicate detection of same object
        iou_threshold_conflict = 0.50  # Medium-high overlap (50%+) = conflicting product, keep higher confidence
        
        def calculate_iou(det1, det2):
            """Calculate IoU between two detections."""
            x1_min, y1_min, x1_max, y1_max = det1['x1'], det1['y1'], det1['x2'], det1['y2']
            x2_min, y2_min, x2_max, y2_max = det2['x1'], det2['y1'], det2['x2'], det2['y2']
            
            inter_x_min = max(x1_min, x2_min)
            inter_y_min = max(y1_min, y2_min)
            inter_x_max = min(x1_max, x2_max)
            inter_y_max = min(y1_max, y2_max)
            
            if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
                return 0.0
            
            inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
            box1_area = (x1_max - x1_min) * (y1_max - y1_min)
            box2_area = (x2_max - x2_min) * (y2_max - y2_min)
            union_area = box1_area + box2_area - inter_area
            
            return inter_area / union_area if union_area > 0 else 0.0
        
        # Cluster detections by spatial location
        for i, det1 in enumerate(sorted_dets):
            if i in used:
                continue
            
            # Start new cluster with this detection (highest confidence so far)
            cluster = [det1]
            used.add(i)
            
            # Find all overlapping detections
            for j, det2 in enumerate(sorted_dets[i+1:], i+1):
                if j in used:
                    continue
                
                iou = calculate_iou(det1, det2)
                
                # High overlap with SAME product = duplicate detection
                if iou > iou_threshold_duplicate and det1['product'] == det2['product']:
                    cluster.append(det2)
                    used.add(j)
                    
                    if DEBUG_MODE:
                        print(f"  Merge duplicate: {det1['product']} + {det2['product']} (IoU={iou:.2f})")
                
                # Medium-high overlap with DIFFERENT product = conflicting prediction
                # Mark det2 as used so we skip it (det1 has higher confidence)
                elif iou > iou_threshold_conflict and det1['product'] != det2['product']:
                    used.add(j)
                    
                    if DEBUG_MODE:
                        print(f"  Skip lower confidence {det2['product']} (conf={det2['confidence']:.2f}): overlaps with {det1['product']} (conf={det1['confidence']:.2f}, IoU={iou:.2f})")
            
            clusters.append(cluster[0])  # Keep only highest confidence from cluster
        
        return clusters
    
    def _merge_nearby_detections_boxes(self, detections):
        """
        Merge overlapping detections of the same product.
        Combines bounding boxes that significantly overlap.
        """
        if not detections:
            return []
        
        # Sort by confidence descending
        sorted_dets = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        merged = []
        used = set()
        iou_threshold = 0.15  # Merge if IoU > 15% (very aggressive merging for overlaps)
        
        def calculate_iou(det1, det2):
            """Calculate Intersection over Union for two detections."""
            x1_min, y1_min, x1_max, y1_max = det1['x1'], det1['y1'], det1['x2'], det1['y2']
            x2_min, y2_min, x2_max, y2_max = det2['x1'], det2['y1'], det2['x2'], det2['y2']
            
            # Calculate intersection
            inter_x_min = max(x1_min, x2_min)
            inter_y_min = max(y1_min, y2_min)
            inter_x_max = min(x1_max, x2_max)
            inter_y_max = min(y1_max, y2_max)
            
            if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
                return 0.0  # No intersection
            
            inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
            
            # Calculate union
            box1_area = (x1_max - x1_min) * (y1_max - y1_min)
            box2_area = (x2_max - x2_min) * (y2_max - y2_min)
            union_area = box1_area + box2_area - inter_area
            
            return inter_area / union_area if union_area > 0 else 0.0
        
        for i, det1 in enumerate(sorted_dets):
            if i in used:
                continue
            
            # Start with this detection
            merged_det = det1.copy()
            used.add(i)
            
            # Find and merge overlapping detections of the same product
            for j, det2 in enumerate(sorted_dets[i+1:], i+1):
                if j in used:
                    continue
                
                # Only merge if same product
                if det2['product'] != det1['product']:
                    continue
                
                # Check if bounding boxes overlap
                iou = calculate_iou(det1, det2)
                
                if iou > iou_threshold:
                    # Merge bounding boxes
                    merged_det['x1'] = min(merged_det['x1'], det2['x1'])
                    merged_det['y1'] = min(merged_det['y1'], det2['y1'])
                    merged_det['x2'] = max(merged_det['x2'], det2['x2'])
                    merged_det['y2'] = max(merged_det['y2'], det2['y2'])
                    merged_det['bbox'] = (merged_det['x1'], merged_det['y1'], merged_det['x2'], merged_det['y2'])
                    
                    # Keep highest confidence
                    if det2['confidence'] > merged_det['confidence']:
                        merged_det['confidence'] = det2['confidence']
                    
                    used.add(j)
                    
                    if DEBUG_MODE:
                        print(f"  Merged duplicate: {det1['product']} (IoU={iou:.2f})")
            
            merged.append(merged_det)
        
        return merged
    
    def _merge_nearby_detections(self, detections):
        """
        Merge duplicate detections of the same product from overlapping tiles.
        Keeps separate product instances (e.g., 2 bottles) as separate detections.
        """
        if not detections:
            return []
        
        # Sort all detections by confidence
        all_dets = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        merged = []
        used = set()
        iou_threshold = 0.5  # Merge if IoU > 50% (only merges true duplicates, preserves separate instances)
        
        def calculate_iou(box1, box2):
            """Calculate Intersection over Union for two boxes."""
            x1_min, y1_min, x1_max, y1_max = box1['x'], box1['y'], box1['x_end'], box1['y_end']
            x2_min, y2_min, x2_max, y2_max = box2['x'], box2['y'], box2['x_end'], box2['y_end']
            
            # Calculate intersection
            inter_x_min = max(x1_min, x2_min)
            inter_y_min = max(y1_min, y2_min)
            inter_x_max = min(x1_max, x2_max)
            inter_y_max = min(y1_max, y2_max)
            
            if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
                return 0.0  # No intersection
            
            inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
            
            # Calculate union
            box1_area = (x1_max - x1_min) * (y1_max - y1_min)
            box2_area = (x2_max - x2_min) * (y2_max - y2_min)
            union_area = box1_area + box2_area - inter_area
            
            return inter_area / union_area if union_area > 0 else 0.0
        
        for i, det1 in enumerate(all_dets):
            if i in used:
                continue
            
            # Start with this detection
            merged_det = det1.copy()
            used.add(i)
            
            # Find and merge duplicate detections of the same product
            for j, det2 in enumerate(all_dets[i+1:], i+1):
                if j in used:
                    continue
                
                # Only merge if same product
                if det2['product'] != det1['product']:
                    continue
                
                # Check if bounding boxes overlap (IoU > threshold)
                iou = calculate_iou(det1, det2)
                
                if iou > iou_threshold:
                    # Overlapping duplicate - merge them
                    merged_det['x'] = min(merged_det['x'], det2['x'])
                    merged_det['y'] = min(merged_det['y'], det2['y'])
                    merged_det['x_end'] = max(merged_det['x_end'], det2['x_end'])
                    merged_det['y_end'] = max(merged_det['y_end'], det2['y_end'])
                    merged_det['confidence'] = max(merged_det['confidence'], det2['confidence'])
                    
                    used.add(j)
            
            if DEBUG_MODE:
                width = merged_det['x_end'] - merged_det['x']
                height = merged_det['y_end'] - merged_det['y']
                print(f"  ✓ {merged_det['product']}: confidence {merged_det['confidence']*100:.1f}%, bbox {width}x{height}")
            
            merged.append(merged_det)
        
        return merged
    
    def filter_detections_with_references(self, detections):
        """Filter to only include products that exist in database."""
        filtered = []
        for product_name, bbox, confidence in detections:
            # Normalize product name: strip whitespace and remove price info in parentheses
            normalized_name = product_name.strip()
            # Remove price info like "(15€)" or "(6€) " from model output
            import re
            normalized_name = re.sub(r'\s*\([0-9.€]+\)\s*', '', normalized_name).strip()
            
            # Try exact match first
            if normalized_name in self.name_to_id_map:
                filtered.append((normalized_name, bbox, confidence))
            else:
                # Try fuzzy matching - check if any CSV product contains the detected name
                matched = False
                for csv_product_name in self.name_to_id_map.keys():
                    # Normalize CSV name too (remove after comma for comparison)
                    csv_base = csv_product_name.split(',')[0].strip().lower()
                    model_base = normalized_name.lower()
                    
                    # Check if names match (either substring or base names match)
                    if (model_base in csv_product_name.lower() or 
                        csv_product_name.lower() in model_base or
                        model_base == csv_base or
                        csv_base in model_base or
                        model_base in csv_base):
                        # Found a match - use the CSV name instead
                        filtered.append((csv_product_name, bbox, confidence))
                        if DEBUG_MODE:
                            print(f"  ✓ Matched '{product_name}' -> '{csv_product_name}'")
                        matched = True
                        break
                
                if not matched:
                    print(f"  ⚠️  '{product_name}' not found in database (skipped)")
        
        return filtered
    
    def build_cart_from_detections(self, detections):
        """Build shopping cart items from detections.
        Groups same products together and increases quantity.
        Each detection = 1 instance of that product.
        """
        valid_detections = self.filter_detections_with_references(detections)
        
        if len(valid_detections) == 0:
            return []
        
        if DEBUG_MODE:
            print(f"\nBuilding cart from {len(valid_detections)} detections:")
        
        # Group detections by product
        product_counts = {}
        product_info_map = {}
        
        for product_name, bbox, confidence in valid_detections:
            product_id = self.name_to_id_map.get(product_name)
            
            if product_id is None:
                print(f"Warning: Product name '{product_name}' not found in products.csv")
                continue
            
            # Get product info
            product_info = self.products_df[self.products_df['product_id'] == product_id]
            
            if len(product_info) == 0:
                print(f"Warning: Product ID '{product_id}' not found in products.csv")
                continue
            
            # Count quantities - EACH detection = 1 product
            if product_id not in product_counts:
                product_counts[product_id] = 0
                product_info_map[product_id] = product_info.iloc[0]
            
            product_counts[product_id] += 1
            
            if DEBUG_MODE:
                print(f"  + {product_name} (qty: {product_counts[product_id]})")
        
        # Build cart items with grouped quantities
        cart_items = []
        for product_id, quantity in product_counts.items():
            row = product_info_map[product_id]
            unit_price = float(row['price'])
            subtotal = unit_price * quantity
            
            cart_items.append({
                'id': product_id,
                'name': row['name'],
                'category': row['category'],
                'unit_price': unit_price,
                'qty': quantity,
                'subtotal': subtotal
            })
        
        return cart_items
    
    def merge_cart_items(self, existing_cart, new_items):
        """Merge new items into cart."""
        cart_dict = {item['id']: item.copy() for item in existing_cart}
        
        for new_item in new_items:
            product_id = new_item['id']
            if product_id in cart_dict:
                cart_dict[product_id]['qty'] += new_item['qty']
                cart_dict[product_id]['subtotal'] = cart_dict[product_id]['unit_price'] * cart_dict[product_id]['qty']
            else:
                cart_dict[product_id] = new_item.copy()
        
        return list(cart_dict.values())
    
    def calculate_totals(self, cart):
        """Calculate cart totals."""
        total_excl_vat = sum(item['subtotal'] for item in cart)
        vat_amount = total_excl_vat * VAT_RATE
        total_incl_vat = total_excl_vat + vat_amount
        
        return {
            'total_excl_vat': total_excl_vat,
            'vat_amount': vat_amount,
            'total_incl_vat': total_incl_vat
        }
    
    def save_receipt(self, cart, totals):
        """Save HTML receipt."""
        Path(RECEIPT_DIR).mkdir(exist_ok=True)
        
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        receipt_filename = f"receipt_{timestamp_str}.html"
        receipt_path = Path(RECEIPT_DIR) / receipt_filename
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Check for logo
        logo_html = ""
        receipt_logo_path = Path(RECEIPT_DIR) / "LOGO.jpeg"
        
        possible_logo_sources = [
            Path("LOGO.jpeg"),
            Path("receipts/LOGO.jpeg"),
            Path(RECEIPT_DIR) / "LOGO.jpeg"
        ]
        
        for source_path in possible_logo_sources:
            if source_path.exists():
                if not receipt_logo_path.exists() or source_path != receipt_logo_path:
                    try:
                        import shutil
                        shutil.copy2(source_path, receipt_logo_path)
                    except:
                        pass
                onerror_attr = "this.style.display='none'"
                logo_html = f'<img src="LOGO.jpeg" alt="Logo" class="logo" onerror="{onerror_attr}">'
                break
        
        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Receipt</title>
    <style>
        @media print {{
            .no-print {{ display: none !important; }}
            body {{ margin: 0; padding: 10px; }}
            .receipt-container {{ margin: 0; padding: 15px; box-shadow: none; }}
        }}
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background: white;
        }}
        .receipt-container {{
            max-width: 500px;
            margin: 0 auto;
            padding: 20px;
            background: white;
        }}
        .header {{
            text-align: center;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 1px solid #ddd;
        }}
        .logo {{
            max-width: 80px;
            max-height: 80px;
            margin: 0 auto 10px;
            display: block;
        }}
        .receipt-info {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 15px;
            font-size: 0.9em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            font-size: 0.9em;
        }}
        th {{
            padding: 8px 5px;
            text-align: left;
            border-bottom: 1px solid #333;
            font-weight: bold;
        }}
        th:last-child, td:last-child {{
            text-align: right;
        }}
        td {{
            padding: 6px 5px;
            border-bottom: 1px solid #ddd;
        }}
        .totals {{
            margin-top: 15px;
            padding-top: 10px;
            border-top: 1px solid #333;
        }}
        .total-line {{
            display: flex;
            justify-content: space-between;
            padding: 4px 0;
        }}
        .total-final {{
            font-weight: bold;
            font-size: 1.1em;
            margin-top: 5px;
            padding-top: 8px;
            border-top: 1px solid #333;
        }}
        .footer {{
            text-align: center;
            margin-top: 15px;
            padding-top: 10px;
            border-top: 1px solid #ddd;
            font-size: 0.85em;
            color: #666;
        }}
        .print-button {{
            position: fixed;
            bottom: 20px;
            right: 20px;
            background: #333;
            color: white;
            border: none;
            padding: 10px 20px;
            font-size: 0.9em;
            cursor: pointer;
            z-index: 1000;
        }}
        .print-button:hover {{
            background: #555;
        }}
    </style>
</head>
<body>
    <div class="receipt-container">
        <div class="header">
            {logo_html}
            <div>Receipt #{timestamp_str}</div>
            <div style="font-size: 0.85em; color: #666; margin-top: 5px;">{timestamp}</div>
        </div>
        
        <table>
            <thead>
                <tr>
                    <th>Product</th>
                    <th>Price</th>
                    <th>Qty</th>
                    <th>Total</th>
                </tr>
            </thead>
            <tbody>
"""
        
        for item in cart:
            html_content += f"""                <tr>
                    <td>{item['name']}</td>
                    <td>€{item['unit_price']:.2f}</td>
                    <td>{item['qty']}</td>
                    <td>€{item['subtotal']:.2f}</td>
                </tr>
"""
        
        html_content += f"""            </tbody>
        </table>
        
        <div class="totals">
            <div class="total-line">
                <span>Subtotal:</span>
                <span>€{totals['total_excl_vat']:.2f}</span>
            </div>
            <div class="total-line">
                <span>VAT (20%):</span>
                <span>€{totals['vat_amount']:.2f}</span>
            </div>
            <div class="total-line total-final">
                <span>Total:</span>
                <span>€{totals['total_incl_vat']:.2f}</span>
            </div>
        </div>
        
        <div class="footer">
            <p>Thank you for your purchase!</p>
        </div>
    </div>
    
    <button class="print-button no-print" onclick="window.print()">
        Print / PDF
    </button>
</body>
</html>"""
        
        try:
            with open(receipt_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"Receipt saved to: {receipt_path}")
            return receipt_path
        except Exception as e:
            print(f"Error saving receipt: {e}")
            return None
    
    def draw_detections(self, image, detections):
        """Draw detections on image."""
        result_image = image.copy()
        
        # Group by product name
        product_detections = {}
        for product_name, _, confidence in detections:
            if product_name not in product_detections or confidence > product_detections[product_name][2]:
                product_detections[product_name] = (product_name, None, confidence)
        
        # Draw text for each product
        y_offset = 40
        for product_name, _, confidence in product_detections.values():
            product_id = self.name_to_id_map.get(product_name, '?')
            label = f"{product_id}: {product_name} ({confidence:.0%})"
            
            cv2.putText(
                result_image,
                label,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            y_offset += 30
        
        return result_image


def print_cart(cart, totals, show_header=True):
    """Print cart to console."""
    if show_header:
        print("\n" + "=" * 80)
        print("SHOPPING CART")
        print("=" * 80)
    else:
        print("\n" + "-" * 80)
        print("UPDATED CART")
        print("-" * 80)
    
    if len(cart) == 0:
        print("Cart is empty.")
        print("=" * 80)
        return
    
    print(f"{'ID':<10} {'Name':<30} {'Category':<15} {'Price':<10} {'Qty':<5} {'Subtotal':<10}")
    print("-" * 80)
    
    for item in cart:
        print(f"{item['id']:<10} {item['name']:<30} {item['category']:<15} "
              f"€{item['unit_price']:<9.2f} {item['qty']:<5} €{item['subtotal']:<9.2f}")
    
    print("-" * 80)
    print(f"{'Subtotal (excl. VAT):':<60} €{totals['total_excl_vat']:.2f}")
    print(f"{'VAT (20%):':<60} €{totals['vat_amount']:.2f}")
    print(f"{'Total (incl. VAT):':<60} €{totals['total_incl_vat']:.2f}")
    print("=" * 80)


def print_receipt(receipt_path):
    """Open receipt in browser."""
    import webbrowser
    import sys
    import os
    from pathlib import Path
    
    if receipt_path is None or not receipt_path.exists():
        print("Cannot print: receipt file not found.")
        return False
    
    try:
        abs_path = Path(receipt_path).resolve()
        
        if sys.platform == 'win32':
            try:
                os.startfile(str(abs_path))
                print(f"Receipt opened in default browser.")
                print(f"Press Ctrl+P to print, or use the browser's print button.")
            except:
                file_url = f'file:///{abs_path}'
                webbrowser.open(file_url)
                print(f"Receipt opened in browser.")
                print(f"Press Ctrl+P to print, or use the browser's print button.")
        else:
            file_url = f'file://{abs_path}'
            webbrowser.open(file_url)
            print(f"Receipt opened in browser.")
            print(f"Press Ctrl+P (Cmd+P on Mac) to print, or use the browser's print button.")
        
        return True
    except Exception as e:
        print(f"Could not open receipt automatically: {e}")
        print(f"Please manually open {receipt_path} in a browser and print (Ctrl+P).")
        return False


def main():
    """Main application."""
    print("=" * 80)
    print("Smart Product Detection Checkout System")
    print("=" * 80)
    print("\nControls:")
    print("  ENTER  - Scan current frame and add products to cart")
    print("  q      - Generate receipt and exit")
    print("  ESC    - Close the system")
    print("\n" + "=" * 80)
    
    # Initialize detector
    detector = ProductDetector()
    
    # Initialize cart
    cart = []
    
    try:
        # Open webcam
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam. Make sure a camera is connected.")
            return
        
        print("\nWebcam opened successfully!")
        print("Waiting for your input...\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read from webcam.")
                break
            
            # Resize for display
            display_frame = frame.copy()
            h, w = display_frame.shape[:2]
            if w > 1280:
                scale = 1280 / w
                new_w, new_h = int(w * scale), int(h * scale)
                display_frame = cv2.resize(display_frame, (new_w, new_h))
            
            # Add cart count
            cart_count = sum(item['qty'] for item in cart)
            cart_text = f"Items in Cart: {cart_count}"
            cv2.putText(display_frame, cart_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Add instructions
            instructions = "ENTER=Scan | q=Checkout | ESC=Exit"
            cv2.putText(display_frame, instructions, (10, display_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Display
            cv2.imshow("Smart Checkout System", display_frame)
            
            # Wait for key with longer timeout (100ms for better key detection)
            key = cv2.waitKey(100) & 0xFF
            
            if key == 27:  # ESC
                print("\nClosing system...")
                break
            
            elif key == ord('q'):  # 'q'
                cap.release()
                cv2.destroyAllWindows()
                
                if len(cart) == 0:
                    print("\nCart is empty. Nothing to checkout.")
                    return
                
                # Calculate and show totals
                totals = detector.calculate_totals(cart)
                print_cart(cart, totals, show_header=True)
                
                # Save and print receipt
                receipt_path = detector.save_receipt(cart, totals)
                if receipt_path:
                    print_receipt(receipt_path)
                
                return
            
            elif key == 13:  # ENTER
                print(f"\n[SCAN] Scanning products...")
                scan_start = time.time()
                
                # Detect products
                detections = detector.detect_products(frame)
                
                elapsed = time.time() - scan_start
                print(f"[SCAN] Completed in {elapsed:.2f}s")
                
                if len(detections) == 0:
                    print("[SCAN] No products detected.")
                else:
                    # Filter by minimum average confidence across detections
                    avg_confidence = sum(det[2] for det in detections) / len(detections)
                    if avg_confidence < CONFIDENCE_THRESHOLD:
                        print(f"[SCAN] Average confidence {avg_confidence:.0%} below threshold - please ensure products are clearly visible")
                    else:
                        # Build cart from detections
                        new_items = detector.build_cart_from_detections(detections)
                        
                        if len(new_items) > 0:
                            # Merge into cart
                            cart = detector.merge_cart_items(cart, new_items)
                            
                            # Show what was added
                            print(f"\n[ADDED] {len(new_items)} product(s):")
                            for item in new_items:
                                print(f"       + {item['name']} (€{item['unit_price']:.2f})")
                            
                            # Show updated cart
                            cart_count = sum(item['qty'] for item in cart)
                            print(f"\n[CART] Total items: {cart_count}")
                            totals = detector.calculate_totals(cart)
                            print_cart(cart, totals, show_header=True)
                            print()
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up
        try:
            cap.release()
        except:
            pass
        cv2.destroyAllWindows()
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
