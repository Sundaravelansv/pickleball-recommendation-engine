import cv2
import numpy as np
import os

def get_face_mask(image_path):
    with open(image_path, "rb") as f:
        img_bytes = f.read()
    
    nparr_orig = np.frombuffer(img_bytes, np.uint8)
    original_img = cv2.imdecode(nparr_orig, cv2.IMREAD_COLOR)
    
    # cv2-based background removal: threshold near-white pixels as background
    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    
    # Clean up noise with morphological operations
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_clean)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_clean)
    
    img_color = cv2.bitwise_and(original_img, original_img, mask=mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    cropped_mask = mask[y:y+h, x:x+w]
    
    # Try morphological opening to remove handle
    kernel_size = int(min(w, h) * 0.20)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    # Opening: Erosion followed by Dilation. Removes the thin handle.
    face_mask = cv2.morphologyEx(cropped_mask, cv2.MORPH_OPEN, kernel)
    
    # To recover the exact shape of the paddle face (since opening might smooth edges),
    # we can find the largest contour in the face_mask, and draw it.
    face_contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if face_contours:
        biggest_face_c = max(face_contours, key=cv2.contourArea)
        final_face_mask = np.zeros_like(cropped_mask)
        cv2.drawContours(final_face_mask, [biggest_face_c], -1, 255, thickness=cv2.FILLED)
    else:
        final_face_mask = cropped_mask
        
    out_dir = "test_output"
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(image_path)
    cv2.imwrite(os.path.join(out_dir, f"orig_mask_{base}"), cropped_mask)
    cv2.imwrite(os.path.join(out_dir, f"face_mask_{base}"), final_face_mask)
    print(f"Processed {base}: w={w}, h={h}, kernel_size={kernel_size}")

if __name__ == "__main__":
    test_dir = r"c:\Users\prave\Downloads\model\datasets"
    for file in os.listdir(test_dir)[:3]:
        if file.endswith(('.jpg', '.jpeg', '.png')):
            get_face_mask(os.path.join(test_dir, file))
