import torch
from PIL import Image
try:
    import clip  # from openai/CLIP
except Exception as e:
    clip = None

def clip_score(image: Image.Image, prompt: str, device: str = "cuda") -> float:
    if clip is None:
        raise ImportError("openai/CLIP not installed. Install via: pip install git+https://github.com/openai/CLIP.git")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    
    try:
        model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
        image_input = preprocess(image).unsqueeze(0).to(device)
        text_input = clip.tokenize([prompt]).to(device)
        
        with torch.no_grad():
            image_features = model.encode_image(image_input)
            text_features = model.encode_text(text_input)
            
            # Check for invalid features before normalization
            if torch.isnan(image_features).any() or torch.isinf(image_features).any():
                return float("nan")
            if torch.isnan(text_features).any() or torch.isinf(text_features).any():
                return float("nan")
            
            # Normalize features
            image_norm = image_features.norm(dim=-1, keepdim=True)
            text_norm = text_features.norm(dim=-1, keepdim=True)
            
            # Avoid division by zero
            if image_norm.item() == 0 or text_norm.item() == 0:
                return float("nan")
                
            image_features = image_features / image_norm
            text_features = text_features / text_norm
            
            score = (image_features * text_features).sum(dim=-1)
            
            # Final check for valid score
            if torch.isnan(score).any() or torch.isinf(score).any():
                return float("nan")
                
        return float(score.item())
        
    except Exception as e:
        # Return NaN if anything goes wrong during CLIP scoring
        return float("nan")
