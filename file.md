# Appendix D: Key Code Snippets

This appendix provides key code snippets that form the core functionality of the Paddle Impact Pro Analyzer.

## 1. FastAPI Application Initialization & Endpoint
From `api.py`:

```python
from fastapi import FastAPI, File, UploadFile, Form
from core.image_processing import preprocess_image, find_impacts

app = FastAPI(title="Paddle Impact Pro API")

@app.post("/analyze/image")
async def process_image(
    file: UploadFile = File(...),
    stroke_type: str = Form("Forehand"),
    min_area: int = Form(10)
):
    image_bytes = await file.read()
    cropped, gray, mask, orig = preprocess_image(image_bytes)
    
    hits = find_impacts(gray, mask, min_area)
    # ... scaling logic ...
    
    return {
        "status": "success",
        "hits": final_hits
    }
```

## 2. Fast Image Preprocessing and Background Removal
From `core/image_processing.py`:

```python
import cv2
import numpy as np
from rembg import remove

def preprocess_image(image_bytes):
    # Downscales image for INSTANT background removal
    nparr_raw = np.frombuffer(image_bytes, np.uint8)
    original_full = cv2.imdecode(nparr_raw, cv2.IMREAD_COLOR)
    
    # Fast rembg on scaled down version
    max_proxy = 640
    h_orig, w_orig = original_full.shape[:2]
    scale_proxy = max_proxy / max(h_orig, w_orig)
    proxy_img = cv2.resize(original_full, (int(w_orig * scale_proxy), int(h_orig * scale_proxy)))

    proxy_bg_removed = remove(proxy_img)
    
    # Handle mask, rotation, and cropping...
    # Return processed images
    return cropped_color, cropped_gray, cropped_mask, original_full
```

## 3. Finding Impact Points
From `core/image_processing.py`:

```python
def find_impacts(gray_img, mask_img, min_area=10):
    # Contrast enhancement & adaptive thresholding
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl1 = clahe.apply(gray_img)
    filtered = cv2.bilateralFilter(cl1, 9, 75, 75)
    thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # ML Based Validation
    # ...
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    hits = []
    # Identify valid impacts
    for c in contours:
        area = cv2.contourArea(c)
        if area > min_area:
            # Add to hits if valid
            pass
            
    return clustered_hits
```

## 4. Zone Calculation and Scoring
From `core/image_processing.py`:

```python
def calculate_zones(hits, img_width, img_height, sweet_spot_center=None):
    max_dist = np.sqrt((img_width/2)**2 + (img_height/2)**2)
    t_sweet = 0.28 * max_dist
    t_surround = 0.58 * max_dist
    
    zones = {'sweet': 0, 'surrounding': 0, 'edge': 0}
    
    for (x, y) in hits:
        dist = np.sqrt((x - sweet_spot_center[0])**2 + (y - sweet_spot_center[1])**2)
        if dist <= t_sweet:
            zones['sweet'] += 1
        elif dist <= t_surround:
            zones['surrounding'] += 1
        else:
            zones['edge'] += 1
            
    # Calculate stats...
    return stats, distances, zone_colors
```

## 5. High Performance Heatmap Generation
From `core/image_processing.py`:

```python
def generate_heatmap(hits, img_width, img_height, sigma=0.1):
    hmap = np.zeros((img_height, img_width), dtype=np.float32)
    for (x, y) in hits:
        if 0 <= x < img_width and 0 <= y < img_height:
            hmap[y, x] += 1.0
            
    blur_k = int(img_width * sigma)
    # Ensure kernel is odd
    if blur_k % 2 == 0: blur_k += 1
    if blur_k < 3: blur_k = 3
    
    heatmap = cv2.GaussianBlur(hmap, (blur_k, blur_k), 0)
    max_val = heatmap.max()
    if max_val > 0: heatmap = heatmap / max_val
    return heatmap
```
