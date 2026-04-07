import cv2
import math
import numpy as np
from scipy.stats import gaussian_kde
from rembg import remove
import joblib
import os

# Load Hit Validation ML Model for the pipeline
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'hit_validation_model.pkl')
try:
    hit_validation_model = joblib.load(MODEL_PATH)
except Exception as e:
    hit_validation_model = None

def preprocess_image(image_bytes):
    """
    Decodes an image from bytes, uses rembg for accurate background removal,
    and crops to the paddle's bounding box.
    Returns the cropped RGB image, Grayscale image, and the original image.
    """
    # Use rembg to remove the background highly accurately
    bg_removed_bytes = remove(image_bytes)
    
    # Load original for reference
    nparr_orig = np.frombuffer(image_bytes, np.uint8)
    original_img = cv2.imdecode(nparr_orig, cv2.IMREAD_COLOR)
    
    # Load background removed image (has alpha channel)
    nparr_rembg = np.frombuffer(bg_removed_bytes, np.uint8)
    img_bg_removed = cv2.imdecode(nparr_rembg, cv2.IMREAD_UNCHANGED)
    
    # Extract the alpha channel as a mask
    if img_bg_removed.shape[2] == 4:
        mask = img_bg_removed[:, :, 3]
        # the colored image without alpha
        img_color = cv2.cvtColor(img_bg_removed, cv2.COLOR_BGRA2BGR)
    else:
        mask = cv2.cvtColor(img_bg_removed, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        img_color = img_bg_removed
        
    # --- HANDLE DETECTION AND ROTATION ---
    contours_rot, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_rot:
        c_rot = max(contours_rot, key=cv2.contourArea)
        rx, ry, rw, rh = cv2.boundingRect(c_rot)
        roi_mask = mask[ry:ry+rh, rx:rx+rw]
        
        k_sz = max(3, int(min(rw, rh) * 0.20))
        kernel_rot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        face_mask_roi = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel_rot)
        handle_mask_roi = cv2.subtract(roi_mask, face_mask_roi)
        
        M_face = cv2.moments(face_mask_roi)
        M_handle = cv2.moments(handle_mask_roi)
        
        if M_face["m00"] > 0 and M_handle["m00"] > 0:
            cx_face = M_face["m10"] / M_face["m00"]
            cy_face = M_face["m01"] / M_face["m00"]
            
            cx_h = M_handle["m10"] / M_handle["m00"]
            cy_h = M_handle["m01"] / M_handle["m00"]
            
            angle_deg = math.degrees(math.atan2(cy_h - cy_face, cx_h - cx_face))
            rot_angle_deg = angle_deg - 90.0
            
            # Apply rotation
            center = (img_color.shape[1] // 2, img_color.shape[0] // 2)
            rot_mat = cv2.getRotationMatrix2D(center, rot_angle_deg, 1.0)
            
            # Pad bounds to prevent clipping
            abs_cos = abs(rot_mat[0,0])
            abs_sin = abs(rot_mat[0,1])
            bound_w = int(img_color.shape[0] * abs_sin + img_color.shape[1] * abs_cos)
            bound_h = int(img_color.shape[0] * abs_cos + img_color.shape[1] * abs_sin)
            
            rot_mat[0, 2] += bound_w/2 - center[0]
            rot_mat[1, 2] += bound_h/2 - center[1]
            
            img_color = cv2.warpAffine(img_color, rot_mat, (bound_w, bound_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
            mask = cv2.warpAffine(mask, rot_mat, (bound_w, bound_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0))
            original_img = cv2.warpAffine(original_img, rot_mat, (bound_w, bound_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

    # Find contours from the clean/rotated mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Assuming largest contour is the paddle
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        cropped_color = img_color[y:y+h, x:x+w]
        
        # We need a grayscale version of the cropped region for scuff detection
        # Re-apply crop on original or color-converted to avoid black bleeding
        cropped_gray = cv2.cvtColor(cropped_color, cv2.COLOR_BGR2GRAY)
        
        # Keep mask for boundary exclusion
        cropped_mask = mask[y:y+h, x:x+w]
        
        # Remove the handle (paddle stick) from the mask
        # The handle is thin compared to the paddle face.
        # A kernel size of ~20% of the minimum dimension is usually larger than the handle width.
        kernel_size = int(min(w, h) * 0.20)
        if kernel_size < 3: kernel_size = 3
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Morphological Opening (Erosion -> Dilation) removes the thin handle.
        face_mask = cv2.morphologyEx(cropped_mask, cv2.MORPH_OPEN, kernel)
        
        # Recover exact shape of the paddle face
        face_contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if face_contours:
            biggest_face_c = max(face_contours, key=cv2.contourArea)
            final_face_mask = np.zeros_like(cropped_mask)
            cv2.drawContours(final_face_mask, [biggest_face_c], -1, 255, thickness=cv2.FILLED)
            # Mask out the handle from the original cropped_mask
            cropped_mask = cv2.bitwise_and(cropped_mask, final_face_mask)
    else:
        cropped_color = original_img
        cropped_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        cropped_mask = np.ones(original_img.shape[:2], dtype=np.uint8) * 255
        
    return cropped_color, cropped_gray, cropped_mask, original_img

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
    
    # Adaptive Threshold (Gaussian) to find dark spots (impacts often leave scuffs or contrasting marks)
    thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
                                   
    # Erode the mask slightly to completely ignore the outside boundary line of the paddle
    # which often triggers as a massive hit due to the high contrast black background
    kernel_erode = np.ones((7,7), np.uint8) # 7x7 isolates the edge sufficiently
    eroded_mask = cv2.erode(mask_img, kernel_erode, iterations=2)
    
    # Filter thresh so it only considers active pixels strictly inside the paddle face
    thresh = cv2.bitwise_and(thresh, thresh, mask=eroded_mask)
                                   
    kernel = np.ones((3,3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Create an elliptical ROI based on the eroded face mask
    # Find the bounding box of the face mask to define the ellipse
    face_contours, _ = cv2.findContours(eroded_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ellipse_mask = np.zeros_like(eroded_mask)
    if face_contours:
        biggest_face_c = max(face_contours, key=cv2.contourArea)
        # Fit an ellipse if possible (needs at least 5 points)
        if len(biggest_face_c) >= 5:
            ellipse = cv2.fitEllipse(biggest_face_c)
            # Reduce the ellipse size significantly to ignore the edge guard and sloped edges 
            # (matches the inner blue region reference)
            scaled_ellipse = (ellipse[0], (ellipse[1][0] * 0.82, ellipse[1][1] * 0.82), ellipse[2])
            cv2.ellipse(ellipse_mask, scaled_ellipse, 255, -1)
        else:
            # Fallback to circle/rectangle based ROI if ellipse fails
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
                
                # Estimate intensity difference (dummy calculation based on gray value)
                intensity_diff = 255 - gray_img[cY, cX] if cY < gray_img.shape[0] and cX < gray_img.shape[1] else 0
                
                is_valid = True
                if hit_validation_model is not None:
                    # ML Based Hit Validation & Refinement
                    features = np.array([[area, circularity, intensity_diff]])
                    pred = hit_validation_model.predict(features)[0]
                    # Also could get heat confidence score: probs = hit_validation_model.predict_proba(features)[0]
                    is_valid = bool(pred == 1)
                
                # STRICT ROI CHECK & ML VALIDATION
                if ellipse_mask[cY, cX] == 255 and is_valid:
                    hits.append((cX, cY))
    
    # Cluster the raw detections into single paddle hits representing a pickleball
    if not hits:
        return []
        
    from sklearn.cluster import DBSCAN
    
    # eps=15 pixels approx. radius of a pickleball impact based on standard image scales
    clustering = DBSCAN(eps=15, min_samples=1).fit(hits)
    
    clustered_hits = []
    labels = clustering.labels_
    
    # Define an approximate area a single pickleball hit covers (in pixels)
    # E.g., a hit is roughly 30x30 pixels
    single_hit_area = 30 * 30
    
    unique_labels = set(labels)
    for label in unique_labels:
        if label == -1:
            continue
            
        cluster_points = [hits[i] for i in range(len(hits)) if labels[i] == label]
        
        # Calculate cluster bounding box
        xs = [pt[0] for pt in cluster_points]
        ys = [pt[1] for pt in cluster_points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        w = max_x - min_x
        h = max_y - min_y
        area = w * h
        
        # If the cluster is tiny (just a few raw points close together), it's 1 hit at the centroid
        if area < single_hit_area * 1.5:
            mean_x = int(sum(pt[0] for pt in cluster_points) / len(cluster_points))
            mean_y = int(sum(pt[1] for pt in cluster_points) / len(cluster_points))
            clustered_hits.append((mean_x, mean_y))
        else:
            # The cluster is large, so it represents multiple overlapping hits
            # Estimate how many hits fit in this area
            num_hits = max(2, int(round(area / single_hit_area)))
            
            # Sub-sample the cluster points to distribute the hits evenly across the large cluster
            # We can pick evenly spaced points from the cluster array
            step = max(1, len(cluster_points) // num_hits)
            for i in range(0, len(cluster_points), step):
                if len(clustered_hits) < len(unique_labels) + num_hits: # safety cap
                    clustered_hits.append(cluster_points[i])
                
    return clustered_hits

def calculate_zones(hits, img_width, img_height, sweet_spot_center=None):
    """
    Calculates distances from sweet spot, assigns zones, and calculates basic stats.
    sweet_spot_center defaults to the image center.
    Returns: stats dict, distances, zone_colors
    """
    if not sweet_spot_center:
        sweet_spot_center = (img_width // 2, img_height // 2)
        
    # Maximum possible distance (half diagonal)
    max_dist = np.sqrt((img_width/2)**2 + (img_height/2)**2)
    
    # Thresholds (percentage of max distance)
    t_sweet = 0.28 * max_dist
    t_surround = 0.58 * max_dist
    
    zones = {'sweet': 0, 'surrounding': 0, 'edge': 0}
    distances = []
    zone_colors = [] # For rendering dots
    
    for (x, y) in hits:
        dist = np.sqrt((x - sweet_spot_center[0])**2 + (y - sweet_spot_center[1])**2)
        distances.append(dist)
        
        if dist <= t_sweet:
            zones['sweet'] += 1
            zone_colors.append('green')
        elif dist <= t_surround:
            zones['surrounding'] += 1
            zone_colors.append('orange')
        else:
            zones['edge'] += 1
            zone_colors.append('red')
            
    total = len(hits)
    stats = {
        'total': total,
        'sweet_count': zones['sweet'],
        'surround_count': zones['surrounding'],
        'edge_count': zones['edge'],
        'sweet_pct': (zones['sweet'] / total * 100) if total > 0 else 0,
        'surround_pct': (zones['surrounding'] / total * 100) if total > 0 else 0,
        'edge_pct': (zones['edge'] / total * 100) if total > 0 else 0,
        'accuracy': 0,
        'consistency': 0
    }
    
    if total > 0:
        # Simple accuracy metric: more sweet spot is better, edge penalizes
        stats['accuracy'] = max(0, min(100, stats['sweet_pct'] + 0.5 * stats['surround_pct'] - 0.5 * stats['edge_pct']))
        # Consistency: lower standard deviation of distances = higher consistency
        std_dev = np.std(distances)
        # Normalize consistency based on max possible deviation (approx max_dist/2)
        stats['consistency'] = max(0, min(100, 100 * (1 - (std_dev / (max_dist/2)))))
        
    return stats, distances, zone_colors

def generate_heatmap(hits, img_width, img_height, sigma=0.1):
    """
    Generates a KDE heatmap based on hit coordinates.
    """
    if not hits or len(hits) < 2:
        return np.zeros((img_height, img_width))
        
    x_coords = [h[0] for h in hits]
    y_coords = [h[1] for h in hits]
    
    # Define grid
    x_grid, y_grid = np.mgrid[0:img_width:complex(img_width), 0:img_height:complex(img_height)]
    positions = np.vstack([x_grid.ravel(), y_grid.ravel()])
    values = np.vstack([x_coords, y_coords])
    
    # Estimate KDE
    try:
        kernel = gaussian_kde(values, bw_method=sigma)
        z = np.reshape(kernel(positions).T, x_grid.shape)
        
        # Normalize 0-1
        z_min, z_max = z.min(), z.max()
        if z_max > z_min:
            z = (z - z_min) / (z_max - z_min)
        else:
            z = np.zeros_like(z)
            
        # Transpose since mgrid indexing is x,y and image indexing is y,x
        return z.T
    except np.linalg.LinAlgError:
        # Fallback if hits are collinear or identical
        return np.zeros((img_height, img_width))
