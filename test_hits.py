import cv2
import os
import numpy as np
from core.image_processing import preprocess_image, find_impacts

def test():
    if not os.path.exists('datasets'):
        print("Error: 'datasets' folder not found")
        return
    
    for f in os.listdir('datasets'):
        input_path = os.path.join('datasets', f)
        with open(input_path, "rb") as file:
            img_bytes = file.read()
        
        cropped_color, cropped_gray, cropped_mask, original_img = preprocess_image(img_bytes)
        hits = find_impacts(cropped_gray, cropped_mask, 10)
        
        print(f"Found {len(hits)} hits in {f}")
        for (x, y) in hits:
            cv2.circle(cropped_color, (x, y), 8, (255, 255, 0), -1)
            
        output_filename = f"test_hits_{os.path.splitext(f)[0]}.png"
        cv2.imwrite(output_filename, cropped_color)
        print(f"Saved output to {output_filename}")

test()
