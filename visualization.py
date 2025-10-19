from PIL import Image
from typing import List
import numpy as np

def side_by_side(images: List[Image.Image], padding: int = 8, bg=(240,240,240)) -> Image.Image:
    widths, heights = zip(*(img.size for img in images))
    total_w = sum(widths) + padding * (len(images) - 1)
    max_h = max(heights)
    canvas = Image.new("RGB", (total_w, max_h), bg)
    x = 0
    for img in images:
        canvas.paste(img, (x, (max_h - img.size[1]) // 2))
        x += img.size[0] + padding
    return canvas
