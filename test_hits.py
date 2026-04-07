import cv2
import os
import numpy as np
from core.image_processing import preprocess_image, find_impacts

def test():
    for f in os.listdir('datasets')[:1]:
        input_path = os.path.join('datasets', f)
        with open(input_path, "rb") as file:
            img_bytes = file.read()
        
        cropped_color, cropped_gray, cropped_mask, original_img = preprocess_image(img_bytes)
        hits = find_impacts(cropped_gray, cropped_mask, 10)
        
        print(f"Found {len(hits)} hits in {f}")
        for (x, y) in hits:
            cv2.circle(cropped_color, (x, y), 8, (255, 255, 0), -1)
            
        cv2.imwrite(f"test_hits_{f}", cropped_color)

test()
