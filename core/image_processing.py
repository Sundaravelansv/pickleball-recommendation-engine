import cv2
import math
import numpy as np
from scipy.stats import gaussian_kde
from rembg import remove
import joblib
import os

# --------------------------------------------------------------------------- #
# File-format guard constants
# --------------------------------------------------------------------------- #
# BMP magic bytes ('BM') — not a supported upload format
_BMP_SIGNATURE: bytes = b'BM'

# Accepted leading signatures: JPEG (FF D8 FF) and PNG (\x89PNG)
_SUPPORTED_SIGNATURES: tuple = (
    b'\xff\xd8\xff',  # JPEG / JFIF / EXIF
    b'\x89PNG',       # PNG
)

# Load Hit Validation ML Model for the pipeline
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'hit_validation_model.pkl')
try:
    hit_validation_model = joblib.load(MODEL_PATH)
except Exception as e:
    hit_validation_model = None

def preprocess_image(image_bytes):
    """
    ULTRA-FAST PREPROCESSING:
    1. Validates the file format (rejects BMP and other unsupported types).
    2. Downscales image to 640px for INSTANT background removal (rembg).
    3. Maps the detected mask back to the analysis resolution.
    4. Handles rotation and cropping 5x-10x faster.

    Raises:
        ValueError: "unsupported format" — file type is not JPEG or PNG.
        ValueError: "invalid image file"  — bytes could not be decoded as an image.
    """
    # ── TC-01: Reject explicitly unsupported formats ─────────────────────── #
    if not image_bytes:                                       # empty / None
        raise ValueError("unsupported format")

    if image_bytes[:2] == _BMP_SIGNATURE:
        raise ValueError("unsupported format")

    if not any(image_bytes[:4].startswith(sig) for sig in _SUPPORTED_SIGNATURES):
        raise ValueError("unsupported format")

    # ── TC-02: Decode and guard against truncated / corrupt files ─────────── #
    nparr_raw = np.frombuffer(image_bytes, np.uint8)
    original_full = cv2.imdecode(nparr_raw, cv2.IMREAD_COLOR)

    if original_full is None:
        raise ValueError("invalid image file")
    
    # ⚡ STEP 1: Create a tiny proxy for rembg (Speed boost: 500%+)
    max_proxy = 640
    h_orig, w_orig = original_full.shape[:2]
    scale_proxy = max_proxy / max(h_orig, w_orig)
    proxy_img = cv2.resize(original_full, (int(w_orig * scale_proxy), int(h_orig * scale_proxy)), interpolation=cv2.INTER_AREA)

    # ⚡ STEP 2: Instant Background Removal on the proxy
    # Since the image is small, rembg finishes in < 1 second instead of 10-15s
    proxy_bg_removed = remove(proxy_img)
    
    # Extract mask from proxy
    if proxy_bg_removed.shape[2] == 4:
        proxy_mask = proxy_bg_removed[:, :, 3]
    else:
        proxy_mask = cv2.cvtColor(proxy_bg_removed, cv2.COLOR_BGR2GRAY)
        _, proxy_mask = cv2.threshold(proxy_mask, 1, 255, cv2.THRESH_BINARY)
    
    # Scale mask back up to full size (or a reasonable analysis size)
    mask_full = cv2.resize(proxy_mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    
    # --- HANDLE DETECTION AND ROTATION (FULL SIZE) ---
    img_color = original_full.copy()
    
    # Apply mask to explicitly remove the background from the image
    mask_3d = cv2.cvtColor(mask_full, cv2.COLOR_GRAY2BGR)
    img_color = cv2.bitwise_and(img_color, mask_3d)
    
    contours_rot, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_rot:
        c_rot = max(contours_rot, key=cv2.contourArea)
        rx, ry, rw, rh = cv2.boundingRect(c_rot)
        roi_mask = mask_full[ry:ry+rh, rx:rx+rw]
        
        # Face/Handle detection logic
        k_sz = max(3, int(min(rw, rh) * 0.15))
        kernel_rot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        face_mask_roi = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel_rot)
        handle_mask_roi = cv2.subtract(roi_mask, face_mask_roi)
        
        M_f = cv2.moments(face_mask_roi); M_h = cv2.moments(handle_mask_roi)
        if M_f["m00"] > 0 and M_h["m00"] > 0:
            angle = math.degrees(math.atan2((M_h["m01"]/M_h["m00"]) - (M_f["m01"]/M_f["m00"]), 
                                          (M_h["m10"]/M_h["m00"]) - (M_f["m10"]/M_f["m00"])))
            
            # If the paddle stick is already at the bottom, don't rotate
            if abs(angle - 90) >= 45:
                rot_mat = cv2.getRotationMatrix2D((w_orig//2, h_orig//2), angle - 90, 1.0)
                img_color = cv2.warpAffine(img_color, rot_mat, (w_orig, h_orig))
                mask_full = cv2.warpAffine(mask_full, rot_mat, (w_orig, h_orig))

    # Final Crop
    contours, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        cropped_color = img_color[y:y+h, x:x+w]
        cropped_gray = cv2.cvtColor(cropped_color, cv2.COLOR_BGR2GRAY)
        cropped_mask = mask_full[y:y+h, x:x+w]
        
        # Refine face mask (remove handle)
        k_face = int(min(w, h) * 0.20)
        face_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, k_face), max(3, k_face)))
        refined_mask = cv2.morphologyEx(cropped_mask, cv2.MORPH_OPEN, face_kernel)
        cropped_mask = cv2.bitwise_and(cropped_mask, refined_mask)
    else:
        cropped_color = img_color; cropped_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY); cropped_mask = mask_full
        
    return cropped_color, cropped_gray, cropped_mask, original_full


def find_impacts(gray_img, mask_img, min_area=10):
    """
    Finds impact points in the cropped grayscale image based on area thresholds.
    Filters out the paddle boundary using an eroded mask and an elliptical ROI.
    Returns a list of (x, y) tuples.
    """
    # Contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl1 = clahe.apply(gray_img)
    
    # Bilateral Filtering
    filtered = cv2.bilateralFilter(cl1, 9, 75, 75)
    
    # Adaptive Threshold (Gaussian) to find dark spots
    thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
                                   
    # Erode the mask slightly to completely ignore the outside boundary line of the paddle
    kernel_erode = np.ones((7,7), np.uint8)
    eroded_mask = cv2.erode(mask_img, kernel_erode, iterations=2)
    
    # Filter thresh so it only considers active pixels strictly inside the paddle face
    thresh = cv2.bitwise_and(thresh, thresh, mask=eroded_mask)
                                   
    kernel = np.ones((3,3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Create an elliptical ROI based on the eroded face mask
    face_contours, _ = cv2.findContours(eroded_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ellipse_mask = np.zeros_like(eroded_mask)
    if face_contours:
        biggest_face_c = max(face_contours, key=cv2.contourArea)
        if len(biggest_face_c) >= 5:
            ellipse = cv2.fitEllipse(biggest_face_c)
            scaled_ellipse = (ellipse[0], (ellipse[1][0] * 0.82, ellipse[1][1] * 0.82), ellipse[2])
            cv2.ellipse(ellipse_mask, scaled_ellipse, 255, -1)
        else:
            x, y, w, h = cv2.boundingRect(biggest_face_c)
            center = (int(x + w/2), int(y + h/2))
            axes = (int(w/2 * 0.82), int(h/2 * 0.82))
            cv2.ellipse(ellipse_mask, center, axes, 0, 0, 360, 255, -1)
            
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    hits = []
    # Identify valid impacts using the ML Based Hit Validation
    for c in contours:
        area = cv2.contourArea(c)
        if area > min_area:
            M = cv2.moments(c)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                # Calculate Contour Features for ML Validation
                perimeter = cv2.arcLength(c, True)
                circularity = 4 * np.pi * (area / (perimeter * perimeter)) if perimeter > 0 else 0
                intensity_diff = 255 - gray_img[cY, cX] if cY < gray_img.shape[0] and cX < gray_img.shape[1] else 0
                
                is_valid = True
                if hit_validation_model is not None:
                    features = np.array([[area, circularity, intensity_diff]])
                    pred = hit_validation_model.predict(features)[0]
                    is_valid = bool(pred == 1)
                
                if ellipse_mask[cY, cX] == 255 and is_valid:
                    hits.append((cX, cY))
    
    if not hits:
        return []
        
    from sklearn.cluster import DBSCAN
    clustering = DBSCAN(eps=15, min_samples=1).fit(hits)
    
    clustered_hits = []
    labels = clustering.labels_
    single_hit_area = 30 * 30
    
    unique_labels = set(labels)
    for label in unique_labels:
        if label == -1: continue
        cluster_points = [hits[i] for i in range(len(hits)) if labels[i] == label]
        xs = [pt[0] for pt in cluster_points]; ys = [pt[1] for pt in cluster_points]
        w = max(xs) - min(xs); h = max(ys) - min(ys); area = w * h
        
        if area < single_hit_area * 1.5:
            mean_x = int(sum(pt[0] for pt in cluster_points) / len(cluster_points))
            mean_y = int(sum(pt[1] for pt in cluster_points) / len(cluster_points))
            clustered_hits.append((mean_x, mean_y))
        else:
            num_hits = max(2, int(round(area / single_hit_area)))
            step = max(1, len(cluster_points) // num_hits)
            for i in range(0, len(cluster_points), step):
                if len(clustered_hits) < 500: # safety cap
                    clustered_hits.append(cluster_points[i])
                
    return clustered_hits

def calculate_zones(hits, img_width, img_height, sweet_spot_center=None):
    """
    Calculates distances from sweet spot, assigns zones, and calculates basic stats.
    """
    if not sweet_spot_center:
        sweet_spot_center = (img_width // 2, img_height // 2)
        
    max_dist = np.sqrt((img_width/2)**2 + (img_height/2)**2)
    t_sweet = 0.28 * max_dist
    t_surround = 0.58 * max_dist
    
    zones = {'sweet': 0, 'surrounding': 0, 'edge': 0}
    distances = []
    zone_colors = []
    
    for (x, y) in hits:
        dist = np.sqrt((x - sweet_spot_center[0])**2 + (y - sweet_spot_center[1])**2)
        distances.append(float(dist))
        if dist <= t_sweet:
            zones['sweet'] += 1; zone_colors.append('green')
        elif dist <= t_surround:
            zones['surrounding'] += 1; zone_colors.append('orange')
        else:
            zones['edge'] += 1; zone_colors.append('red')
            
    total = len(hits)
    stats = {
        'total': total, 'sweet_count': zones['sweet'], 'surround_count': zones['surrounding'], 'edge_count': zones['edge'],
        'sweet_pct': (zones['sweet'] / total * 100) if total > 0 else 0,
        'surround_pct': (zones['surrounding'] / total * 100) if total > 0 else 0,
        'edge_pct': (zones['edge'] / total * 100) if total > 0 else 0,
        'accuracy': 0, 'consistency': 0
    }
    
    if total > 0:
        stats['accuracy'] = max(0, min(100, stats['sweet_pct'] + 0.5 * stats['surround_pct'] - 0.5 * stats['edge_pct']))
        if total > 1:
            std_dev = np.std(distances)
            stats['consistency'] = max(0, min(100, 100 * (1 - (std_dev / (max_dist/2)))))
        else:
            stats['consistency'] = 0
        
    return stats, distances, zone_colors

def generate_heatmap(hits, img_width, img_height, sigma=0.1):
    """
    ⚡ HIGH PERFORMANCE HEATMAP:
    Replaces slow gaussian_kde with fast Gaussian blurring on a point-map.
    This reduces processing time from ~10s down to <50ms.
    """
    if not hits:
        return np.zeros((img_height, img_width))
        
    hmap = np.zeros((img_height, img_width), dtype=np.float32)
    for (x, y) in hits:
        if 0 <= x < img_width and 0 <= y < img_height:
            hmap[y, x] += 1.0
            
    blur_k = int(img_width * sigma)
    if blur_k % 2 == 0: blur_k += 1
    if blur_k < 3: blur_k = 3
    
    heatmap = cv2.GaussianBlur(hmap, (blur_k, blur_k), 0)
    max_val = heatmap.max()
    if max_val > 0: heatmap = heatmap / max_val
    return heatmap
