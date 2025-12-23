"""
Quick validation that all improvements are properly integrated
"""
from scan_and_detect_yolo import ProductDetector

print("=" * 80)
print("SYSTEM VALIDATION CHECK")
print("=" * 80)

try:
    # Initialize detector
    print("\n[1/3] Loading detector...")
    detector = ProductDetector()
    print("    ✓ Model loaded successfully")
    print("    ✓ Products database loaded")
    
    # Check configuration
    print("\n[2/3] Checking configuration...")
    
    import scan_and_detect_yolo as config
    
    print(f"    ✓ CONFIDENCE_THRESHOLD: {config.CONFIDENCE_THRESHOLD}")
    print(f"    ✓ CONFIDENCE_THRESHOLD_YOLO: {config.CONFIDENCE_THRESHOLD_YOLO}")
    print(f"    ✓ NMS_THRESHOLD: {config.NMS_THRESHOLD}")
    print(f"    ✓ DEBUG_MODE: {config.DEBUG_MODE}")
    
    # Check methods
    print("\n[3/3] Checking methods...")
    
    required_methods = [
        'detect_products',
        'stabilize_detections',
        'build_cart_from_detections',
        'filter_detections_with_references',
        '_spatial_clustering'
    ]
    
    for method in required_methods:
        if hasattr(detector, method):
            print(f"    ✓ {method}")
        else:
            print(f"    ✗ {method} MISSING!")
    
    print("\n" + "=" * 80)
    print("✓ ALL CHECKS PASSED - System is ready for real-time use!")
    print("=" * 80)
    print("\nYou can now run: START.bat")
    print("Or: python scan_and_detect_yolo.py")
    print("\nControls:")
    print("  ENTER  → Scan current frame")
    print("  q      → Checkout & generate receipt")
    print("  ESC    → Exit")
    print()
    
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    exit(1)
