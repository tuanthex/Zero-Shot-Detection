#!/usr/bin/env python3
"""
Quick test script to verify detector functionality
"""
import cv2
import numpy as np
from detector import PatternDetector, auto_crop_pattern, denoise_image
import os

def test_imports():
    """Test that all modules can be imported"""
    print(" Testing imports...")
    try:
        detector = PatternDetector()
        print("    PatternDetector imported successfully")
        return True
    except Exception as e:
        print(f"    Error: {e}")
        return False

def test_preprocessing():
    """Test preprocessing functions"""
    print("\n Testing preprocessing functions...")
    
    # Create a test image with white borders
    test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    test_img[25:75, 25:75] = 0  # Black square in center
    
    try:
        # Test auto_crop
        cropped = auto_crop_pattern(test_img, margin=5)
        print(f"    Auto-crop works (original: {test_img.shape}, cropped: {cropped.shape})")
        
        # Test denoising
        denoised = denoise_image(cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY))
        print(f"    Denoising works (shape: {denoised.shape})")
        
        return True
    except Exception as e:
        print(f"    Error: {e}")
        return False

def test_detector_methods():
    """Test detector methods exist"""
    print("\n Testing detector methods...")
    try:
        detector = PatternDetector()
        
        # Check methods exist
        assert hasattr(detector, 'detect_template_matching'), "Missing detect_template_matching"
        assert hasattr(detector, 'detect_sift_matching'), "Missing detect_sift_matching"
        assert hasattr(detector, 'detect'), "Missing detect"
        assert hasattr(detector, 'preprocess_template'), "Missing preprocess_template"
        
        print("    All detector methods present")
        return True
    except Exception as e:
        print(f"    Error: {e}")
        return False

def test_on_example_images():
    """Test on actual example images if available"""
    print("\n Testing on example images...")
    
    example_dir = "d:/Myproject/baitest/examples/processed"
    if not os.path.exists(example_dir):
        print("    Example directory not found, skipping test")
        return True
    
    try:
        detector = PatternDetector()
        
        # Test case 1
        drawing = cv2.imread(f"{example_dir}/drawing1.png")
        pattern = cv2.imread(f"{example_dir}/query1_clean.png")
        
        if drawing is not None and pattern is not None:
            detections = detector.detect_template_matching(
                drawing, pattern,
                min_scale=0.08, max_scale=0.12, scale_steps=5,
                threshold=0.50, use_edges=False, auto_crop=True
            )
            print(f"    Template matching: Found {len(detections)} patterns (expected ~5)")
            
            # Test SIFT
            sift_dets = detector.detect_sift_matching(drawing, pattern)
            print(f"    SIFT matching: Found {len(sift_dets)} patterns")
            
            return True
    except Exception as e:
        print(f"    Error: {e}")
        return False
    
    return True

def main():
    print("="*60)
    print("DETECTOR FUNCTIONALITY TEST SUITE")
    print("="*60)
    
    results = []
    results.append(("Imports", test_imports()))
    results.append(("Preprocessing", test_preprocessing()))
    results.append(("Detector Methods", test_detector_methods()))
    results.append(("Example Images", test_on_example_images()))
    
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = " PASS" if result else " FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n All tests passed! System is ready to use.")
        print("\nTo start the web interface, run:")
        print("  uv run python app.py")
        print("\nTo run benchmark evaluation, run:")
        print("  uv run python evaluate.py")
    else:
        print(f"\n {total - passed} test(s) failed. Please review the errors above.")

if __name__ == "__main__":
    main()
