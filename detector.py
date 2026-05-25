import cv2
import numpy as np


def binary_mask_iou(mask_a, mask_b):
    """Compute IoU between two binary masks."""
    a = mask_a > 0
    b = mask_b > 0
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(intersection / (union + 1e-8))

def auto_crop_pattern(img, margin=10):
    """
    Auto-crop pattern image by removing excessive white/background margins.
    This improves template matching by removing noise and unnecessary padding.
    
    Args:
        img: Input image (grayscale or BGR)
        margin: Minimum margin to keep around detected content
    
    Returns:
        Cropped image
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Drawings are typically dark foreground on a bright background.
    # Invert the threshold so contours track the symbol strokes instead of the page.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return img

    img_h, img_w = gray.shape
    min_area = max(4, int(0.0003 * img_h * img_w))
    max_area = int(0.6 * img_h * img_w)
    candidate_boxes = []

    for label_idx in range(1, num_labels):
        x, y, w, h, area = stats[label_idx]
        touches_border = x == 0 or y == 0 or (x + w) >= img_w or (y + h) >= img_h
        if area < min_area or area > max_area or touches_border:
            continue
        candidate_boxes.append((x, y, w, h, area))

    # Fallback for tightly cropped templates that genuinely touch the image border.
    if not candidate_boxes:
        for label_idx in range(1, num_labels):
            x, y, w, h, area = stats[label_idx]
            if area < min_area or area > max_area:
                continue
            candidate_boxes.append((x, y, w, h, area))

    if not candidate_boxes:
        return img

    x_min, y_min = img_w, img_h
    x_max, y_max = 0, 0
    for x, y, w, h, _ in candidate_boxes:
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)
    
    # Apply margin
    x_min = max(0, x_min - margin)
    y_min = max(0, y_min - margin)
    x_max = min(img.shape[1], x_max + margin)
    y_max = min(img.shape[0], y_max + margin)
    
    if x_max <= x_min or y_max <= y_min:
        return img
    
    return img[y_min:y_max, x_min:x_max]


def extract_primary_symbol(img, margin=8):
    """
    Extract the most likely symbol component from a loosely cropped pattern image.
    This helps when the uploaded pattern still contains surrounding text or wires.
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return img

    img_h, img_w = gray.shape
    center_x = img_w / 2.0
    center_y = img_h / 2.0
    min_area = max(12, int(0.001 * img_h * img_w))
    best_score = None
    best_box = None

    for label_idx in range(1, num_labels):
        x, y, w, h, area = stats[label_idx]
        if area < min_area:
            continue
        if w < 8 or h < 8:
            continue

        aspect_ratio = max(w / max(h, 1), h / max(w, 1))
        if aspect_ratio > 6:
            continue

        touches_border = x == 0 or y == 0 or (x + w) >= img_w or (y + h) >= img_h
        center_dist = abs((x + w / 2.0) - center_x) + abs((y + h / 2.0) - center_y)
        # Prefer substantial components near the center and not glued to the border.
        score = area - 0.25 * center_dist - (0.5 * area if touches_border else 0)

        if best_score is None or score > best_score:
            best_score = score
            best_box = (x, y, w, h)

    if best_box is None:
        return auto_crop_pattern(img, margin=margin)

    x, y, w, h = best_box
    x_min = max(0, x - margin)
    y_min = max(0, y - margin)
    x_max = min(img_w, x + w + margin)
    y_max = min(img_h, y + h + margin)
    return img[y_min:y_max, x_min:x_max]


def denoise_image(img, method='bilateral'):
    """
    Denoise image to handle noise and artifacts in scanned drawings.
    
    Args:
        img: Input image
        method: 'bilateral' (good for edges), 'morphological', or 'median'
    
    Returns:
        Denoised image
    """
    if method == 'bilateral':
        # Bilateral filter preserves edges while denoising
        return cv2.bilateralFilter(img, 9, 75, 75)
    elif method == 'morphological':
        # Morphological operations for line art
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
        return img
    else:  # median
        return cv2.medianBlur(img, 5)


def nms(boxes, scores, iou_threshold=0.3, iom_threshold=0.5):
    """
    Non-Maximum Suppression.
    boxes: list of [x, y, w, h]
    scores: list of confidence scores
    """
    if len(boxes) == 0:
        return []
    
    boxes = np.array(boxes, dtype=float)
    scores = np.array(scores, dtype=float)
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    areas = boxes[:, 2] * boxes[:, 3]
    
    order = scores.argsort()[::-1]
    keep = []
    
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        if order.size == 1:
            break
            
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        union = areas[i] + areas[order[1:]] - inter
        iou = inter / (union + 1e-8)
        
        # Intersection over Minimum area (to catch nested boxes)
        min_areas = np.minimum(areas[i], areas[order[1:]])
        iom = inter / (min_areas + 1e-8)
        
        # Keep indices that do not overlap significantly
        inds = np.where((iou <= iou_threshold) & (iom <= iom_threshold))[0]
        order = order[inds + 1]
        
    return keep

class PatternDetector:
    def __init__(self):
        pass

    def _is_excluded_candidate_region(self, bbox, drawing_shape):
        """Exclude title block and legend regions that often cause false matches."""
        x, y, w, h = bbox
        draw_h, draw_w = drawing_shape[:2]
        cx = x + w / 2.0
        cy = y + h / 2.0

        in_title_block = cx >= draw_w * 0.72 and cy >= draw_h * 0.58
        in_bottom_right_corner = cx >= draw_w * 0.62 and cy >= draw_h * 0.74
        in_bottom_left_notes = cx <= draw_w * 0.28 and cy >= draw_h * 0.84
        return in_title_block or in_bottom_right_corner or in_bottom_left_notes

    def _verify_candidate(
        self,
        gray_drawing,
        bbox,
        rotated_mask,
        min_mask_iou=0.2,
        min_template_coverage=0.55,
        min_patch_precision=0.55,
    ):
        """Verify a raw match by comparing foreground masks inside the candidate box."""
        x, y, w, h = bbox
        patch = gray_drawing[y:y + h, x:x + w]
        if patch.shape[:2] != rotated_mask.shape[:2]:
            return False, 0.0

        _, patch_mask = cv2.threshold(
            patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        patch_mask = (patch_mask > 0).astype(np.uint8) * 255
        template_fg = rotated_mask > 0
        patch_fg = patch_mask > 0

        template_pixels = np.count_nonzero(template_fg)
        if template_pixels < 8:
            return False, 0.0

        overlap = np.count_nonzero(template_fg & patch_fg)
        template_coverage = overlap / (template_pixels + 1e-8)
        patch_pixels = np.count_nonzero(patch_fg)
        patch_precision = overlap / (patch_pixels + 1e-8)
        mask_iou = binary_mask_iou(rotated_mask, patch_mask)
        is_valid = (
            mask_iou >= min_mask_iou
            and template_coverage >= min_template_coverage
            and patch_precision >= min_patch_precision
        )
        return is_valid, mask_iou
    
    def preprocess_template(self, template_img, auto_crop=True, denoise_method='bilateral'):
        """
        Preprocess template with auto-crop and denoising.
        
        Args:
            template_img: Input template image
            auto_crop: Whether to auto-crop the template
            denoise: Whether to denoise the template
        
        Returns:
            Processed template image
        """
        if auto_crop:
            template_img = auto_crop_pattern(template_img, margin=5)
        
        if len(template_img.shape) == 3:
            gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = template_img.copy()

        if denoise_method and denoise_method != 'none':
            gray = denoise_image(gray, method=denoise_method)

        return gray
        
    def detect_template_matching(self, drawing_img, template_img, 
                                  min_scale=0.05, max_scale=0.5, scale_steps=15,
                                  rotations=[0, 90, 180, 270], threshold=0.5,
                                  use_edges=True, auto_crop=True, denoise_method='bilateral'):
        """
        Multi-scale, multi-rotation template matching using OpenCV.
        
        Args:
            drawing_img: Drawing image to search in
            template_img: Pattern template to search for
            min_scale: Minimum scale factor
            max_scale: Maximum scale factor
            scale_steps: Number of scale steps to search
            rotations: List of rotation angles to try
            threshold: Confidence threshold for detections
            use_edges: Use Canny edge detection for better matching
            auto_crop: Auto-crop the template to remove margins
        
        Returns:
            List of detections with bbox, score, scale, angle
        """
        # Convert to grayscale
        if len(drawing_img.shape) == 3:
            gray_drawing = cv2.cvtColor(drawing_img, cv2.COLOR_BGR2GRAY)
        else:
            gray_drawing = drawing_img.copy()
        
        # Preprocess template
        gray_template = self.preprocess_template(
            template_img,
            auto_crop=auto_crop,
            denoise_method=denoise_method,
        )
        _, drawing_mask = cv2.threshold(
            gray_drawing, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
            
        _, template_mask_base = cv2.threshold(
            gray_template, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Optional: pre-process with Canny edge detection
        if use_edges:
            # technical drawings have high contrast, so standard Canny thresholds work well
            edge_drawing = cv2.Canny(gray_drawing, 50, 150)
            edge_template = cv2.Canny(gray_template, 50, 150)
            
            search_drawing = edge_drawing
            search_template_base = edge_template
            match_method = cv2.TM_CCOEFF_NORMED
        else:
            # Match on binary foreground masks to reduce false positives from repeated grayscale regions.
            search_drawing = drawing_mask
            search_template_base = template_mask_base
            match_method = cv2.TM_CCORR_NORMED
            
        h_draw, w_draw = search_drawing.shape
        h_temp_base, w_temp_base = search_template_base.shape
        
        raw_detections = []
        scales = np.linspace(min_scale, max_scale, scale_steps)
        
        # Loop over scales and rotations
        for scale in scales:
            w_scaled = int(w_temp_base * scale)
            h_scaled = int(h_temp_base * scale)
            
            if w_scaled < 10 or h_scaled < 10 or w_scaled >= w_draw or h_scaled >= h_draw:
                continue
                
            # Resize template to current scale
            resized_template = cv2.resize(search_template_base, (w_scaled, h_scaled), interpolation=cv2.INTER_AREA)
            resized_mask = cv2.resize(template_mask_base, (w_scaled, h_scaled), interpolation=cv2.INTER_NEAREST)
            resized_mask = (resized_mask > 0).astype(np.uint8) * 255
            
            for angle in rotations:
                # Rotate the template
                if angle == 0:
                    rotated_template = resized_template
                    rotated_mask = resized_mask
                elif angle == 90:
                    rotated_template = cv2.rotate(resized_template, cv2.ROTATE_90_CLOCKWISE)
                    rotated_mask = cv2.rotate(resized_mask, cv2.ROTATE_90_CLOCKWISE)
                elif angle == 180:
                    rotated_template = cv2.rotate(resized_template, cv2.ROTATE_180)
                    rotated_mask = cv2.rotate(resized_mask, cv2.ROTATE_180)
                elif angle == 270:
                    rotated_template = cv2.rotate(resized_template, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    rotated_mask = cv2.rotate(resized_mask, cv2.ROTATE_90_COUNTERCLOCKWISE)
                else:
                    # Custom angle rotation
                    center = (w_scaled // 2, h_scaled // 2)
                    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
                    rotated_template = cv2.warpAffine(resized_template, rot_mat, (w_scaled, h_scaled), 
                                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    rotated_mask = cv2.warpAffine(
                        resized_mask,
                        rot_mat,
                        (w_scaled, h_scaled),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    )
                
                h_rot, w_rot = rotated_template.shape
                if w_rot >= w_draw or h_rot >= h_draw:
                    continue
                
                # Skip if template is too small after rotation
                if rotated_template.sum() < 10 or np.count_nonzero(rotated_mask) < 8:
                    continue
                    
                # Run template matching
                if use_edges:
                    res = cv2.matchTemplate(search_drawing, rotated_template, match_method)
                else:
                    res = cv2.matchTemplate(search_drawing, rotated_template, match_method, mask=rotated_mask)
                
                # Keep only local maxima so one true match does not emit hundreds of overlapping boxes.
                peak_window = max(3, min(w_rot, h_rot) // 2)
                if peak_window % 2 == 0:
                    peak_window += 1
                kernel = np.ones((peak_window, peak_window), dtype=np.uint8)
                local_max = cv2.dilate(res, kernel)
                peak_mask = (res >= threshold) & (res == local_max)
                peak_points = np.argwhere(peak_mask)

                for pt_y, pt_x in peak_points:
                    score = float(res[pt_y, pt_x])
                    if not np.isfinite(score):
                        continue
                    bbox = [int(pt_x), int(pt_y), int(w_rot), int(h_rot)]
                    if self._is_excluded_candidate_region(bbox, gray_drawing.shape):
                        continue
                    min_mask_iou = 0.22 if use_edges else 0.38
                    min_template_coverage = 0.55 if use_edges else 0.4
                    min_patch_precision = 0.45 if use_edges else 0.35
                    is_valid, mask_iou = self._verify_candidate(
                        gray_drawing,
                        bbox,
                        rotated_mask,
                        min_mask_iou=min_mask_iou,
                        min_template_coverage=min_template_coverage,
                        min_patch_precision=min_patch_precision,
                    )
                    if not is_valid:
                        continue

                    raw_detections.append({
                        'bbox': bbox,
                        'score': score,
                        'mask_iou': float(mask_iou),
                        'scale': float(scale),
                        'angle': float(angle)
                    })
                    
        # Apply NMS
        if raw_detections:
            bboxes = [d['bbox'] for d in raw_detections]
            scores = [d['score'] for d in raw_detections]
            
            keep_indices = nms(bboxes, scores, iou_threshold=0.3, iom_threshold=0.4)
            
            final_detections = []
            for idx in keep_indices:
                final_detections.append(raw_detections[idx])
        else:
            final_detections = []
            
        return final_detections

    def detect_sift_matching(self, drawing_img, template_img, ratio_threshold=0.75, min_matches=4):
        """
        SIFT-based keypoint clustering for detecting multiple template instances.
        """
        # Convert to grayscale
        if len(drawing_img.shape) == 3:
            gray_drawing = cv2.cvtColor(drawing_img, cv2.COLOR_BGR2GRAY)
        else:
            gray_drawing = drawing_img.copy()
            
        if len(template_img.shape) == 3:
            gray_template = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
        else:
            gray_template = template_img.copy()
            
        # Initialize SIFT
        sift = cv2.SIFT_create()
        kp_temp, des_temp = sift.detectAndCompute(gray_template, None)
        kp_draw, des_draw = sift.detectAndCompute(gray_drawing, None)
        
        if des_temp is None or des_draw is None or len(kp_temp) < 4 or len(kp_draw) < 4:
            return []
            
        # Match features
        bf = cv2.BFMatcher()
        matches = bf.knnMatch(des_temp, des_draw, k=2)
        
        # Apply Lowe's ratio test and group matches by their drawing keypoint positions
        good_matches = []
        for m, n in matches:
            if m.distance < ratio_threshold * n.distance:
                good_matches.append(m)
                
        if len(good_matches) < min_matches:
            return []
            
        # Retrieve mapped points on drawing
        pts_draw = np.float32([kp_draw[m.trainIdx].pt for m in good_matches])
        pts_temp = np.float32([kp_temp[m.queryIdx].pt for m in good_matches])
        
        # Spatial clustering to group matches belonging to different instances
        from sklearn.cluster import DBSCAN
        db = DBSCAN(eps=150, min_samples=min_matches).fit(pts_draw)
        labels = db.labels_
        
        unique_labels = set(labels)
        detections = []
        
        h_t, w_t = gray_template.shape
        temp_corners = np.float32([[0, 0], [w_t, 0], [w_t, h_t], [0, h_t]]).reshape(-1, 1, 2)
        
        for label in unique_labels:
            if label == -1:
                continue  # Ignore noise
                
            cluster_mask = (labels == label)
            cluster_pts_temp = pts_temp[cluster_mask]
            cluster_pts_draw = pts_draw[cluster_mask]
            
            if len(cluster_pts_draw) < min_matches:
                continue
                
            # Estimate homography for this cluster
            H, inliers = cv2.findHomography(cluster_pts_temp, cluster_pts_draw, cv2.RANSAC, 5.0)
            if H is not None and np.sum(inliers) >= min_matches:
                # Map corners to drawing
                try:
                    mapped_corners = cv2.perspectiveTransform(temp_corners, H)
                    # Get axis-aligned bounding box
                    xs = mapped_corners[:, 0, 0]
                    ys = mapped_corners[:, 0, 1]
                    x = int(np.min(xs))
                    y = int(np.min(ys))
                    w = int(np.max(xs) - x)
                    h = int(np.max(ys) - y)
                    
                    # Validate box bounds
                    if w > 10 and h > 10 and w < gray_drawing.shape[1] and h < gray_drawing.shape[0]:
                        # Calculate confidence as fraction of inliers to template keypoints
                        score = float(np.sum(inliers) / len(kp_temp))
                        score = min(score, 1.0)
                        
                        detections.append({
                            'bbox': [x, y, w, h],
                            'score': score,
                            'scale': float(w / w_t),
                            'angle': 0.0  # SIFT handles rotation natively, but homography-based rotation is complex to extract
                        })
                except:
                    pass
                    
        # Apply NMS
        bboxes = [d['bbox'] for d in detections]
        scores = [d['score'] for d in detections]
        
        keep_indices = nms(bboxes, scores, iou_threshold=0.3)
        final_detections = []
        for idx in keep_indices:
            final_detections.append(detections[idx])
            
        return final_detections

    def merge_detections(self, det1, det2, iou_threshold=0.3, iom_threshold=0.4):
        """Merge two detection lists and apply NMS.
        det1, det2: lists of detection dicts with keys 'bbox' and 'score'.
        Returns a combined list after NMS.
        """
        combined = det1 + det2
        if not combined:
            return []
        bboxes = [d['bbox'] for d in combined]
        scores = [d['score'] for d in combined]
        keep = nms(bboxes, scores, iou_threshold=iou_threshold, iom_threshold=iom_threshold)
        return [combined[i] for i in keep]

    def detect(self, drawing_img, template_img, min_scale=0.05, max_scale=0.5, scale_steps=10,
               rotations=[0, 90, 180, 270], threshold=0.5, use_edges=True, auto_crop=True):
        """Run both template matching and SIFT detection, merge results.
        
        Args:
            drawing_img: Drawing image to search in
            template_img: Pattern template to search for
            min_scale: Minimum scale factor
            max_scale: Maximum scale factor
            scale_steps: Number of scale steps
            rotations: List of rotation angles
            threshold: Confidence threshold
            use_edges: Use edge detection
            auto_crop: Auto-crop the template
        
        Returns:
            List of detections with 'bbox' and 'score'
        """
        # Template matching detections
        tm_dets = self.detect_template_matching(
            drawing_img, template_img,
            min_scale=min_scale, max_scale=max_scale, scale_steps=scale_steps,
            rotations=rotations, threshold=threshold, use_edges=use_edges, auto_crop=auto_crop)
        # SIFT detections
        sift_dets = self.detect_sift_matching(drawing_img, template_img)
        # Merge and apply NMS
        merged = self.merge_detections(tm_dets, sift_dets)
        return merged
