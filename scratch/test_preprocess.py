import sys
import os
sys.path.append(os.getcwd())
from core.image_processing import preprocess_image

img_path = 'img15.jpeg' # I saw this in the root dir earlier
if os.path.exists(img_path):
    with open(img_path, 'rb') as f:
        img_bytes = f.read()
    try:
        cropped, gray, mask, orig = preprocess_image(img_bytes)
        print("Success: Image preprocessed successfully!")
        print(f"Cropped shape: {cropped.shape}")
    except Exception as e:
        print(f"Error: {e}")
else:
    print(f"Error: Test image {img_path} not found.")
