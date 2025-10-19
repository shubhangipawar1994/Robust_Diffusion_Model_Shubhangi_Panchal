from skimage.metrics import structural_similarity as ssim
from PIL import Image
import numpy as np

def ssim_image_pair(im1: Image.Image, im2: Image.Image) -> float:
    try:
        a = np.array(im1.convert("L"))
        b = np.array(im2.convert("L"))
        
        # Check for invalid arrays
        if np.isnan(a).any() or np.isinf(a).any() or np.isnan(b).any() or np.isinf(b).any():
            return float("nan")
        
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        
        # Ensure we have valid dimensions
        if h <= 0 or w <= 0:
            return float("nan")
            
        a = a[:h, :w]
        b = b[:h, :w]
        
        score = ssim(a, b, data_range=255)
        
        # Check if the result is valid
        if np.isnan(score) or np.isinf(score):
            return float("nan")
            
        return float(score)
        
    except Exception as e:
        # Return NaN if anything goes wrong during SSIM calculation
        return float("nan")
