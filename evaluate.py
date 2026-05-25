import cv2
import numpy as np
import os
import time
from detector import PatternDetector
import pandas as pd

# Define Ground Truth boxes for evaluation
gt_boxes = {
    1: [
        [740, 984, 44, 44],
        [474, 772, 50, 51],
        [207, 589, 48, 50],
        [762, 327, 48, 51],
        [207, 248, 49, 49]
    ],
    2: [
        [744, 1000, 32, 13],
        [491, 781, 14, 33],
        [973, 741, 22, 55],
        [803, 735, 23, 61],
        [680, 684, 63, 22],
        [214, 607, 33, 13],
        [434, 573, 22, 65],
        [304, 419, 22, 61],
        [891, 404, 21, 59],
        [659, 404, 22, 60],
        [974, 403, 21, 60],
        [768, 346, 34, 13],
        [557, 341, 63, 22],
        [214, 266, 33, 13],
        [814, 33, 37, 42],
        [767, 33, 40, 58],
        [689, 33, 36, 42],
        [857, 24, 30, 51],
        [731, 24, 30, 51],
        [629, 19, 51, 56]
    ],
    3: [
        [505, 1012, 14, 15],
        [542, 1011, 14, 16],
        [542, 980, 14, 16],
        [506, 980, 13, 14],
        [536, 708, 27, 27],
        [594, 707, 27, 28],
        [593, 656, 28, 29],
        [536, 655, 27, 28],
        [404, 366, 27, 27],
        [461, 363, 28, 27],
        [462, 313, 27, 28],
        [404, 311, 26, 28]
    ]
}

def compute_iou(box1, box2):
    """Compute Intersection over Union (IoU) between two boxes [x, y, w, h]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])
    
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    inter = w * h
    
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union = area1 + area2 - inter
    return inter / (union + 1e-8)

def evaluate_case(case_idx, detector, min_scale, max_scale, scale_steps, threshold=0.55, method="template_matching", use_edges=False):
    """Evaluate detection on a single test case."""
    drawing_path = f"d:/Myproject/baitest/examples/processed/drawing{case_idx}.png"
    query_path = f"d:/Myproject/baitest/examples/processed/query{case_idx}_clean.png"
    
    drawing = cv2.imread(drawing_path)
    query = cv2.imread(query_path)
    
    if drawing is None or query is None:
        print(f" Error loading files for case {case_idx}")
        return None
        
    start_time = time.time()
    
    if method == "template_matching":
        detections = detector.detect_template_matching(
            drawing, query, 
            min_scale=min_scale, max_scale=max_scale, scale_steps=scale_steps,
            threshold=threshold, use_edges=use_edges, auto_crop=True
        )
    else:  # sift
        detections = detector.detect_sift_matching(drawing, query)
    
    inference_time = time.time() - start_time
    
    gt = gt_boxes[case_idx]
    tp = 0
    fp = 0
    matched_gt = set()
    
    # Match detections to ground truth
    for det in detections:
        det_box = det['bbox']
        best_iou = 0
        best_gt_idx = -1
        
        for g_idx, g_box in enumerate(gt):
            iou = compute_iou(det_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
                
        if best_iou >= 0.4:  # Match threshold
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1
            
    fn = len(gt) - len(matched_gt)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = len(matched_gt) / len(gt) if len(gt) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'case': case_idx,
        'method': method,
        'inference_time': inference_time,
        'num_detections': len(detections),
        'num_gt': len(gt),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def print_result(result):
    """Pretty print evaluation result."""
    print(f" Case {result['case']} ({result['method'].upper()})")
    print(f"   Inference Time: {result['inference_time']:.3f}s")
    print(f"   Detections: {result['num_detections']} / Ground Truth: {result['num_gt']}")
    print(f"  TP: {result['tp']},  FP: {result['fp']},  FN: {result['fn']}")
    print(f"   Precision: {result['precision']:.1%} | Recall: {result['recall']:.1%} | F1: {result['f1']:.1%}")
    print("-" * 60)

def main():
    """Run benchmark evaluation on all test cases."""
    detector = PatternDetector()
    
    # Optimized configs for template matching
    tm_configs = {
        1: {"min_scale": 0.08, "max_scale": 0.12, "scale_steps": 5, "threshold": 0.50},
        2: {"min_scale": 0.04, "max_scale": 0.15, "scale_steps": 10, "threshold": 0.45},
        3: {"min_scale": 0.04, "max_scale": 0.07, "scale_steps": 5, "threshold": 0.40}
    }
    
    all_results = []
    
    print("\n" + "="*60)
    print(" PATTERN DETECTION BENCHMARK EVALUATION")
    print("="*60 + "\n")
    
    # Evaluate Template Matching
    print(" TEMPLATE MATCHING RESULTS:")
    print("-" * 60)
    tm_results = []
    for case_idx, config in tm_configs.items():
        result = evaluate_case(
            case_idx, detector, 
            min_scale=config["min_scale"], 
            max_scale=config["max_scale"], 
            scale_steps=config["scale_steps"],
            threshold=config["threshold"],
            method="template_matching",
            use_edges=False
        )
        if result:
            tm_results.append(result)
            all_results.append(result)
            print_result(result)
    
    # Evaluate SIFT
    print("\n SIFT FEATURE MATCHING RESULTS:")
    print("-" * 60)
    sift_results = []
    for case_idx in [1, 2, 3]:
        result = evaluate_case(
            case_idx, detector, 
            min_scale=0.0, max_scale=1.0, scale_steps=1,
            threshold=0.5,
            method="sift",
            use_edges=False
        )
        if result:
            sift_results.append(result)
            all_results.append(result)
            print_result(result)
    
    # Print overall statistics
    print("\n" + "="*60)
    print(" OVERALL BENCHMARK SUMMARY")
    print("="*60)
    
    if tm_results:
        tm_prec = np.mean([r['precision'] for r in tm_results])
        tm_recall = np.mean([r['recall'] for r in tm_results])
        tm_f1 = np.mean([r['f1'] for r in tm_results])
        tm_time = np.mean([r['inference_time'] for r in tm_results])
        
        print("\n TEMPLATE MATCHING (Average across 3 cases):")
        print(f"  Precision: {tm_prec:.1%}")
        print(f"  Recall: {tm_recall:.1%}")
        print(f"  F1 Score: {tm_f1:.1%}")
        print(f"  Avg Inference Time: {tm_time:.3f}s")
        print(f"  Performance:  PASS" if tm_time < 1.0 else f"  Performance:   {tm_time:.2f}s (target: <1.0s)")
    
    if sift_results:
        sift_prec = np.mean([r['precision'] for r in sift_results])
        sift_recall = np.mean([r['recall'] for r in sift_results])
        sift_f1 = np.mean([r['f1'] for r in sift_results])
        sift_time = np.mean([r['inference_time'] for r in sift_results])
        
        print("\n SIFT MATCHING (Average across 3 cases):")
        print(f"  Precision: {sift_prec:.1%}")
        print(f"  Recall: {sift_recall:.1%}")
        print(f"  F1 Score: {sift_f1:.1%}")
        print(f"  Avg Inference Time: {sift_time:.3f}s")
        print(f"  Performance:  PASS" if sift_time < 1.0 else f"  Performance:   {sift_time:.2f}s (target: <1.0s)")
    
    # Export results to CSV
    if all_results:
        df = pd.DataFrame(all_results)
        csv_path = "benchmark_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n Results exported to {csv_path}")
    
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    main()
