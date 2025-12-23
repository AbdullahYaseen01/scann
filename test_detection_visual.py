"""
Test detection with visual output showing bounding boxes
"""
import cv2
import numpy as np
from scan_and_detect_yolo import ProductDetector
from pathlib import Path

# Initialize detector
print("Initializing detector...")
detector = ProductDetector()

# Test image path
image_path = Path(r"Collection_Gold_Prestige_(12_)_frame_119.jpg")

if not image_path.exists():
    print(f"Error: Image not found at {image_path}")
    exit(1)

print(f"\nTesting image: {image_path}")
print("=" * 80)

# Load image
image = cv2.imread(str(image_path))
if image is None:
    print(f"Error: Could not load image from {image_path}")
    exit(1)

h, w = image.shape[:2]
print(f"Image size: {w}x{h}")

# Run detection
detections = detector.detect_products(image)

# Create visualization
visual = image.copy()
colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

if len(detections) > 0:
    for idx, (product_name, bbox, confidence) in enumerate(detections):
        x1, y1, x2, y2 = bbox
        color = colors[idx % len(colors)]
        
        # Draw bounding box
        cv2.rectangle(visual, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"{product_name} {confidence*100:.0f}%"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        label_bg = [max(0, y1-25), min(h, y1+5), max(0, x1), min(w, x1+label_size[0]+5)]
        
        cv2.rectangle(visual, (label_bg[2], label_bg[0]), (label_bg[3], label_bg[1]), color, -1)
        cv2.putText(visual, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

# Save visualization
output_path = Path("test_detection_output.jpg")
cv2.imwrite(str(output_path), visual)
print(f"\n✓ Visualization saved to: {output_path}")

print(f"\n{'=' * 80}")
print(f"DETECTION RESULTS: {len(detections)} product(s) detected")
print(f"{'=' * 80}")

if len(detections) == 0:
    print("No products detected.")
else:
    print("\nDetections:")
    for i, (product_name, bbox, confidence) in enumerate(detections, 1):
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        coverage = (width * height) / (w * h) * 100
        print(f"\n  {i}. {product_name}")
        print(f"     ├─ Confidence: {confidence*100:.1f}%")
        print(f"     ├─ Box size: {width}x{height}")
        print(f"     ├─ Coverage: {coverage:.1f}% of image")
        print(f"     └─ Position: ({x1}, {y1}) to ({x2}, {y2})")
    
    # Build cart
    print(f"\n{'=' * 80}")
    print("CART GENERATION")
    print(f"{'=' * 80}")
    cart_items = detector.build_cart_from_detections(detections)
    
    if cart_items:
        print(f"\n✓ {len(cart_items)} product type(s) added to cart\n")
        total = 0
        for item in cart_items:
            subtotal = item['unit_price'] * item['qty']
            total += subtotal
            print(f"  • {item['name']}")
            print(f"    └─ {item['qty']} × €{item['unit_price']:.2f} = €{subtotal:.2f}")
        
        vat = total * 0.20
        print(f"\n  Subtotal (excl. VAT): €{total:.2f}")
        print(f"  VAT (20%):            €{vat:.2f}")
        print(f"  Total (incl. VAT):    €{total + vat:.2f}")
    else:
        print("⚠️  No valid products in database matching detections.")

print(f"\n{'=' * 80}\n")

# Show debug stats
print("DEBUG INFORMATION:")
print(f"  Model classes: {len(detector.class_names)}")
print(f"  Database products: {len(detector.products_df)}")
print(f"  Confidence threshold: 0.45")
print(f"  YOLO confidence filter: 0.40")
print(f"  NMS threshold: 0.45")
print()
