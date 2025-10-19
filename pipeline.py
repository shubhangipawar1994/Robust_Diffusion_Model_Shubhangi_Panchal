import warnings
from typing import Callable, Optional, Dict, Any
from dataclasses import dataclass
import numpy as np

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

# Suppress the specific diffusers RuntimeWarning about invalid values in cast
warnings.filterwarnings("ignore", message="invalid value encountered in cast", category=RuntimeWarning)

@dataclass
class CallbackConfig:
    """Configuration for step-level corruption via diffusers callback."""
    step_to_corrupt: Optional[int] = None
    mode: str = "gaussian"  # {"gaussian", "replace", "none"}
    strength: float = 0.1

class RobustSDPipeline:
    def __init__(self, model_name: str = "stabilityai/stable-diffusion-2-1", device: str = "auto", torch_dtype=None):
        # Auto-detect best available device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
                self.torch_dtype = torch_dtype or torch.float16
            elif torch.backends.mps.is_available():
                self.device = "mps"
                # MPS works best with float32 for diffusion models
                self.torch_dtype = torch_dtype or torch.float32
            else:
                self.device = "cpu"
                self.torch_dtype = torch_dtype or torch.float32
        else:
            self.device = device
            # Set appropriate dtype based on device
            if device == "mps":
                self.torch_dtype = torch_dtype or torch.float32
            elif device == "cuda":
                self.torch_dtype = torch_dtype or torch.float16
            else:
                self.torch_dtype = torch_dtype or torch.float32
        
        print(f"Using device: {self.device} with dtype: {self.torch_dtype}")
        
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_name, 
            torch_dtype=self.torch_dtype,
            variant="fp16" if self.torch_dtype == torch.float16 else None
        )
        self.pipe = self.pipe.to(self.device)

        # Safety checker can be slow; allow disabling if needed
        if hasattr(self.pipe, "safety_checker") and self.pipe.safety_checker is None:
            pass

    def _callback_on_step_end(self, cb_cfg: CallbackConfig):
        """Create callback function for modern diffusers API."""
        if cb_cfg is None or cb_cfg.mode == "none" or cb_cfg.step_to_corrupt is None:
            return None

        def _fn(pipe, step_index, timestep, callback_kwargs):
            # In modern diffusers, latents are in callback_kwargs["latents"]
            latents = callback_kwargs.get("latents", None)
            if latents is None:
                return callback_kwargs

            if step_index == cb_cfg.step_to_corrupt:
                print(f"Applying {cb_cfg.mode} corruption at step {step_index}")
                if cb_cfg.mode == "gaussian":
                    noise = torch.randn_like(latents)
                    # Clamp noise to prevent extreme values
                    noise = torch.clamp(noise, -3.0, 3.0)  # 3-sigma clipping
                    latents = latents + cb_cfg.strength * noise
                elif cb_cfg.mode == "replace":
                    replacement = torch.randn_like(latents) * cb_cfg.strength
                    # Clamp replacement values to reasonable range
                    replacement = torch.clamp(replacement, -2.0, 2.0)
                    latents = replacement
                
                # Always clamp final latents to prevent extreme values
                latents = torch.clamp(latents, -4.0, 4.0)  # Reasonable latent space range
                callback_kwargs["latents"] = latents
                
            return callback_kwargs
        return _fn

    @torch.inference_mode()
    def generate_image(self, prompt: str, seed: int = 42, steps: int = 30, guidance_scale: float = 7.5,
                       height: int = 512, width: int = 512, cb_cfg: Optional[CallbackConfig] = None):
        generator = torch.manual_seed(seed)
        callback = None
        out_kwargs = {}

        # Use modern diffusers callback API
        callback = self._callback_on_step_end(cb_cfg) if cb_cfg else None
        
        try:
            out = self.pipe(
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                generator=generator,
                callback_on_step_end=callback,
                callback_on_step_end_tensor_inputs=["latents"] if callback else None,
                output_type="pt",  # Return tensors instead of PIL to validate
            )
        except TypeError as e:
            # Fallback for older API or compatibility issues
            if cb_cfg and cb_cfg.step_to_corrupt is not None:
                warnings.warn(f"callback_on_step_end not supported: {e}. Skipping step corruption.")
            out = self.pipe(
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                generator=generator,
                output_type="pt",  # Return tensors instead of PIL to validate
            )
        
        # Handle potential NaN/inf values before conversion to PIL
        image_tensor = out.images[0]
        
        # Check for and handle invalid values
        if torch.isnan(image_tensor).any() or torch.isinf(image_tensor).any():
            warnings.warn("Generated image contains NaN or infinite values. Clamping to valid range.")
            # Replace NaN and inf with valid values
            image_tensor = torch.nan_to_num(image_tensor, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Ensure values are in expected range [0, 1] for stable diffusion output
        image_tensor = torch.clamp(image_tensor, 0.0, 1.0)
        
        # Convert to PIL image manually to avoid the casting warning
        image_np = (image_tensor.cpu().numpy() * 255).astype("uint8")
        if len(image_np.shape) == 3:
            image_np = image_np.transpose(1, 2, 0)  # CHW -> HWC
        
        return Image.fromarray(image_np)
