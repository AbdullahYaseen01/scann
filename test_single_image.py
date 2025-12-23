"""
Test detection on a single image file
"""
import cv2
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

print(f"\n{'=' * 80}")
print(f"RESULTS: {len(detections)} product(s) detected")
print(f"{'=' * 80}")

if len(detections) == 0:
    print("No products detected.")
else:
    print("\nDetections:")
    for i, (product_name, bbox, confidence) in enumerate(detections, 1):
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        print(f"\n  {i}. {product_name}")
        print(f"     Confidence: {confidence*100:.1f}%")
        print(f"     Box size: {width}x{height}")
        print(f"     Position: ({x1}, {y1}) to ({x2}, {y2})")
    
    # Build cart
    print(f"\n{'=' * 80}")
    print("Building cart from detections...")
    cart_items = detector.build_cart_from_detections(detections)
    
    if cart_items:
        print(f"\nCart items ({len(cart_items)}):")
        total = 0
        for item in cart_items:
            subtotal = item['unit_price'] * item['qty']
            total += subtotal
            print(f"  - {item['name']}")
            print(f"    Qty: {item['qty']} × €{item['unit_price']:.2f} = €{subtotal:.2f}")
        
        print(f"\nTotal (excl. VAT): €{total:.2f}")
    else:
        print("No valid products in database matching detections.")

print(f"\n{'=' * 80}\n")
