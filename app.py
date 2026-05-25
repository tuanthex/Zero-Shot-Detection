import gradio as gr
import cv2
import numpy as np
import pandas as pd
import json
import os
import time
import socket
from detector import PatternDetector, extract_primary_symbol

detector = PatternDetector()


def find_available_port(preferred_port=7860, host="127.0.0.1", search_limit=20):
    """Return the first available TCP port, preferring the configured default."""
    for port in range(preferred_port, preferred_port + search_limit):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex((host, port)) != 0:
                return port
    raise OSError(f"No available port found in range {preferred_port}-{preferred_port + search_limit - 1}")


def run_detector_with_fallback(
    drawing_bgr,
    pattern_img,
    min_scale,
    max_scale,
    scale_steps,
    threshold,
    method,
    use_edges,
    auto_crop,
    denoise_method,
):
    """Run the selected detector and fall back to template matching when SIFT misses line-art symbols."""
    if method == "Template Matching":
        detections = detector.detect_template_matching(
            drawing_bgr,
            pattern_img,
            min_scale=min_scale,
            max_scale=max_scale,
            scale_steps=int(scale_steps),
            threshold=threshold,
            use_edges=use_edges,
            auto_crop=auto_crop,
            denoise_method=denoise_method,
        )
        return detections, "Template Matching"

    detections = detector.detect_sift_matching(drawing_bgr, pattern_img)
    if detections:
        return detections, "SIFT Feature Matching"

    fallback_detections = detector.detect_template_matching(
        drawing_bgr,
        pattern_img,
        min_scale=min_scale,
        max_scale=max_scale,
        scale_steps=int(scale_steps),
        threshold=threshold,
        use_edges=use_edges,
        auto_crop=auto_crop,
        denoise_method=denoise_method,
    )
    return fallback_detections, "SIFT -> Template Matching Fallback"


def run_detection_attempts(
    drawing_bgr,
    pattern_img,
    min_scale,
    max_scale,
    scale_steps,
    threshold,
    method,
    use_edges,
    auto_crop,
    denoise_method,
):
    """Try the original pattern first, then a symbol-focused crop if needed."""
    diagnostics = []
    detections, actual_method = run_detector_with_fallback(
        drawing_bgr,
        pattern_img,
        min_scale,
        max_scale,
        scale_steps,
        threshold,
        method,
        use_edges,
        auto_crop,
        denoise_method,
    )
    diagnostics.append(f"original={pattern_img.shape[1]}x{pattern_img.shape[0]}")
    if detections:
        return detections, actual_method, diagnostics

    focused_pattern = extract_primary_symbol(pattern_img, margin=8)
    diagnostics.append(f"focused={focused_pattern.shape[1]}x{focused_pattern.shape[0]}")

    if focused_pattern.shape[:2] == pattern_img.shape[:2]:
        return detections, actual_method, diagnostics

    retry_detections, retry_method = run_detector_with_fallback(
        drawing_bgr,
        focused_pattern,
        min_scale,
        max_scale,
        scale_steps,
        threshold,
        method,
        use_edges,
        auto_crop,
        denoise_method,
    )
    if retry_detections:
        return retry_detections, f"{retry_method} (Focused Symbol)", diagnostics

    return detections, actual_method, diagnostics

def process_detection(drawing_img, pattern_files, min_scale, max_scale, scale_steps, threshold, method, use_edges, auto_crop, denoise_method):
    """Run detection for each uploaded pattern file and merge results.
    drawing_img: Gradio Image (numpy array)
    pattern_files: list of file paths uploaded via gr.File (multiple)
    Returns annotated image, detection table, JSON of all detections, and timing info.
    """
    if drawing_img is None or not pattern_files:
        return None, None, "{}", "Please upload both a drawing and at least one pattern image."
    
    try:
        start_total = time.time()
        
        # Convert drawing to BGR for OpenCV
        drawing_bgr = cv2.cvtColor(np.array(drawing_img), cv2.COLOR_RGB2BGR)
        all_detections = []
        method_summaries = []
        pattern_diagnostics = []
        
        # Process each pattern
        for file_idx, file_obj in enumerate(pattern_files):
            # Handle both list of strings or list of file objects depending on Gradio version
            pattern_path = file_obj.name if hasattr(file_obj, 'name') else file_obj
            pattern_img = cv2.imread(pattern_path)
            if pattern_img is None:
                continue
            start_det = time.time()
            dets, actual_method, diagnostics = run_detection_attempts(
                drawing_bgr,
                pattern_img,
                min_scale,
                max_scale,
                scale_steps,
                threshold,
                method,
                use_edges,
                auto_crop,
                denoise_method,
            )
            
            det_time = time.time() - start_det
            method_summaries.append(f"P{file_idx + 1}: {actual_method}")
            pattern_diagnostics.append(f"P{file_idx + 1}: {', '.join(diagnostics)}")
            
            # Tag detections with pattern index
            for det in dets:
                det['pattern_idx'] = file_idx + 1
                det['detection_time'] = det_time
                det['method_used'] = actual_method
            
            # Merge with existing detections
            all_detections.extend(dets)
        
        total_time = time.time() - start_total
        
        # Draw detections on copy of original drawing
        annotated = drawing_img.copy()
        draw_canvas = np.array(annotated)
        overlay = draw_canvas.copy()
        alpha = 0.3
        
        records = []
        for idx, det in enumerate(all_detections):
            x, y, w, h = det['bbox']
            score = det['score']
            scale = det.get('scale', 1.0)
            angle = det.get('angle', 0.0)
            pattern_idx = det.get('pattern_idx', 1)
            
            # Use strong red highlight by default, green for very confident matches
            if score >= 0.8:
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)
            
            # Draw translucent filled highlight
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
            
            # Draw bold border box on top
            cv2.rectangle(draw_canvas, (x, y), (x + w, y + h), color, 4)
            
            # Draw label on top-left of box with contrasting background
            label_text = f"P{pattern_idx} #{idx+1}"
            text_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            label_w, label_h = text_size
            label_x = x
            label_y = y - 10 if y - 10 > label_h + 6 else y + label_h + 12
            cv2.rectangle(draw_canvas, (label_x - 2, label_y - label_h - 6),
                          (label_x + label_w + 8, label_y), (0, 0, 0), -1)
            cv2.putText(draw_canvas, label_text, (label_x + 4, label_y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            
            records.append({
                "ID": idx + 1,
                "Pattern": f"P{pattern_idx}",
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "confidence": f"{score:.1%}",
                "scale": f"{scale:.2f}",
                "rotation": f"{angle:.0f}°"
            })
        
        # Blend overlay for translucent highlighting
        draw_canvas = cv2.addWeighted(overlay, alpha, draw_canvas, 1 - alpha, 0)
        annotated_img = cv2.cvtColor(draw_canvas, cv2.COLOR_BGR2RGB)
        # Save annotated image to outputs folder for reference
        output_dir = os.path.join(os.path.dirname(__file__), "outputs")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"annotated_{int(time.time())}.png")
        cv2.imwrite(output_path, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
        df = pd.DataFrame(records) if len(records) > 0 else pd.DataFrame(
            columns=["ID", "Pattern", "x", "y", "width", "height", "confidence", "scale", "rotation"])
        
        # Create JSON output
        json_output = {
            "summary": {
                "total_detections": len(all_detections),
                "total_patterns": len(pattern_files),
                "inference_time_seconds": round(total_time, 2),
                "requested_method": method,
                "method_used": method_summaries
            },
            "detections": [
                {
                    "id": idx + 1,
                    "pattern": f"P{det.get('pattern_idx', 1)}",
                    "bbox": det['bbox'],
                    "confidence": round(det['score'], 3),
                    "scale": round(det.get('scale', 1.0), 3),
                    "rotation_degrees": round(det.get('angle', 0.0), 1),
                    "method_used": det.get('method_used', method),
                }
                for idx, det in enumerate(all_detections)
            ]
        }
        json_str = json.dumps(json_output, indent=2)
        
        # Create timing info
        timing_info = f"""
        ⏱️ **Performance Summary**
        - Total Detections: {len(all_detections)}
        - Pattern Images: {len(pattern_files)}
        - Total Inference Time: {total_time:.2f}s
        - Average Time/Pattern: {total_time / len(pattern_files):.2f}s
        - Detection Mode Used: {", ".join(method_summaries) if method_summaries else method}
        - Pattern Diagnostics: {"; ".join(pattern_diagnostics) if pattern_diagnostics else "N/A"}
        - Output Image Saved: {output_path}
        - Status:  PASS (< 60s) if {total_time:.1f}s < 60s else  FAIL
        """

        if not all_detections:
            timing_info += """

        **No detections found**
        - Uploaded pattern may still include screenshot borders or too much background.
        - Try using a tighter crop around only the component symbol.
        - For BOM drawings, `Template Matching` is usually more reliable than `SIFT Feature Matching`.
        """
        
        return annotated_img, df, json_str, timing_info
        
    except Exception as e:
        error_msg = f" Error during processing: {str(e)}"
        return None, pd.DataFrame(), "{}", error_msg

# Scaffold example lists
example_dir = "d:/Myproject/baitest/examples/processed"
examples = []
if os.path.exists(example_dir):
    for i in [1, 2, 3]:
        q_path = f"{example_dir}/query{i}_clean.png"
        d_path = f"{example_dir}/drawing{i}.png"
        if os.path.exists(q_path) and os.path.exists(d_path):
            if i == 1:
                examples.append([d_path, q_path, 0.08, 0.12, 5, 0.50, "Template Matching", False, True, "bilateral"])
            elif i == 2:
                examples.append([d_path, q_path, 0.04, 0.15, 10, 0.50, "Template Matching", False, True, "bilateral"])
            elif i == 3:
                examples.append([d_path, q_path, 0.04, 0.08, 5, 0.45, "Template Matching", False, True, "bilateral"])

# Gradio Interface Custom CSS for premium styling
custom_css = """
footer {visibility: hidden}
.title-box {text-align: center; margin-bottom: 20px;}
.title-box h1 {color: #2563eb; font-size: 2.5em; font-weight: 800;}
.title-box p {color: #6b7280; font-size: 1.1em;}
.stats-box {background: #f3f4f6; padding: 15px; border-radius: 8px; margin: 10px 0;}
"""

with gr.Blocks() as demo:
    gr.HTML(
        """
        <div class="title-box">
            <h1> SOTATEK AI - Drawing Pattern Detection</h1>
            <p>Zero-Shot pattern search and localization on grayscale Bill of Materials (BOM) drawings</p>
            <p style="font-size: 0.9em; color: #999;">Multi-scale, multi-rotation, CPU-optimized (< 1s/pattern)</p>
        </div>
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            drawing_input = gr.Image(type="numpy", label=" Drawing Image (BOM)")
            pattern_input = gr.File(label=" Pattern Image(s) - Multiple Patterns Supported", 
                                   file_count="multiple", file_types=["image"])
            
            with gr.Accordion("Detection Parameters", open=True):
                method_choice = gr.Radio(
                    choices=["Template Matching", "SIFT Feature Matching"], 
                    value="Template Matching", 
                    label="Detection Method"
                )
                
                with gr.Row():
                    min_scale = gr.Slider(0.01, 1.0, value=0.04, step=0.01, label="Min Scale")
                    max_scale = gr.Slider(0.01, 2.0, value=0.15, step=0.01, label="Max Scale")
                
                with gr.Row():
                    scale_steps = gr.Slider(1, 50, value=10, step=1, label="Scale Steps")
                    threshold = gr.Slider(0.1, 1.0, value=0.50, step=0.05, label="Confidence Threshold")
                
                with gr.Row():
                    use_edges = gr.Checkbox(value=False, label="Edge Detection (Canny)")
                    auto_crop = gr.Checkbox(value=True, label="Auto-Crop Pattern")
                
                denoise_method = gr.Radio(
                    choices=["bilateral", "morphological", "median", "none"], 
                    value="bilateral", 
                    label="Denoising"
                )
                
            detect_btn = gr.Button(" Detect Patterns", variant="primary", size="lg")
            
        with gr.Column(scale=1):
            output_image = gr.Image(type="numpy", label=" Detection Overlay")
            
            with gr.Tab(" Detection List"):
                output_table = gr.Dataframe(
                    headers=["ID", "Pattern", "x", "y", "width", "height", "confidence", "scale", "rotation"],
                    datatype=["number", "string", "number", "number", "number", "number", "string", "string", "string"],
                    label="Detections Table"
                )
                
            with gr.Tab(" JSON Output"):
                output_json = gr.Code(language="json", label="JSON Coordinates with Summary")
            
            with gr.Tab("Performance"):
                output_stats = gr.Markdown("Timing information will appear here after detection")
                
    gr.Examples(
        examples=examples,
        inputs=[drawing_input, pattern_input, min_scale, max_scale, scale_steps, threshold, method_choice, use_edges, auto_crop, denoise_method],
        outputs=[output_image, output_table, output_json, output_stats],
        fn=process_detection,
        cache_examples=False,
        label=" SOTATEK Assessment Example Test Cases"
    )
    
    detect_btn.click(
        fn=process_detection,
        inputs=[drawing_input, pattern_input, min_scale, max_scale, scale_steps, threshold, method_choice, use_edges, auto_crop, denoise_method],
        outputs=[output_image, output_table, output_json, output_stats]
    )

if __name__ == "__main__":
    host = "127.0.0.1"
    port = find_available_port(preferred_port=7860, host=host, search_limit=50)
    print(f"Launching Gradio app on http://{host}:{port}")
    demo.launch(server_name=host, server_port=port,
                theme=gr.themes.Default(primary_hue="blue", secondary_hue="gray"),
                css=custom_css)
