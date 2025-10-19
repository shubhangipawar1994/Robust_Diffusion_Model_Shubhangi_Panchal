import os
import tempfile
import numpy as np
from pathlib import Path
from PIL import Image
import warnings
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from typing import List, Union
from scipy.linalg import sqrtm

class MPSFIDCalculator:
    """
    MPS-optimized FID calculator for Apple Silicon Macs.
    Uses native PyTorch operations instead of torch_fidelity for MPS compatibility.
    """
    
    def __init__(self, device="auto", batch_size=16):
        """Initialize MPS-compatible FID calculator."""
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        self.batch_size = batch_size
        self.inception_model = None
        print(f"MPS FID Calculator initialized with device: {self.device}")
        
    def _load_inception_model(self):
        """Load and prepare InceptionV3 model for feature extraction."""
        if self.inception_model is None:
            # Load pre-trained InceptionV3
            self.inception_model = models.inception_v3(pretrained=True, transform_input=False)
            self.inception_model.eval()
            
            # Remove final classification layers to get features
            # Use the features before the final avgpool and fc layers
            self.inception_model.fc = nn.Identity()
            self.inception_model.AuxLogits.fc = nn.Identity()
            
            # Move to device
            self.inception_model.to(self.device)
            
            # Create transform for InceptionV3
            self.transform = transforms.Compose([
                transforms.Resize((299, 299)),  # InceptionV3 input size
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def _extract_features_batch(self, images: List[Image.Image]) -> torch.Tensor:
        """Extract features from a batch of images using InceptionV3."""
        self._load_inception_model()
        
        features_list = []
        
        # Process images in batches
        for i in range(0, len(images), self.batch_size):
            batch_images = images[i:i + self.batch_size]
            batch_tensors = []
            
            for img in batch_images:
                # Ensure RGB format
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # Apply transforms
                img_tensor = self.transform(img)
                batch_tensors.append(img_tensor)
            
            # Stack batch tensors
            batch_tensor = torch.stack(batch_tensors).to(self.device)
            
            # Extract features
            with torch.no_grad():
                if self.device == "mps":
                    # MPS compatibility: ensure float32
                    batch_tensor = batch_tensor.float()
                
                features = self.inception_model(batch_tensor)
                
                # Handle InceptionV3 output (it returns a tuple during training)
                if isinstance(features, tuple):
                    features = features[0]
                
                # Flatten features and move to CPU
                features = features.view(features.size(0), -1).cpu()
                features_list.append(features)
        
        # Concatenate all features
        all_features = torch.cat(features_list, dim=0)
        return all_features
    
    def _calculate_fid_statistics(self, features: torch.Tensor) -> tuple:
        """Calculate mean and covariance for FID computation."""
        # Convert to numpy for statistical calculations
        features_np = features.numpy()
        
        # Calculate mean
        mu = np.mean(features_np, axis=0)
        
        # Calculate covariance
        sigma = np.cov(features_np, rowvar=False)
        
        return mu, sigma
    
    def _calculate_fid_from_statistics(self, mu1, sigma1, mu2, sigma2, eps=1e-6):
        """Calculate FID score from precomputed statistics."""
        # Calculate squared difference of means
        diff = mu1 - mu2
        
        # Product might be almost singular
        covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            msg = ('fid calculation produces singular product; '
                   'adding %s to diagonal of cov estimates') % eps
            print(msg)
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))
        
        # Numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError('Imaginary component {}'.format(m))
            covmean = covmean.real
        
        tr_covmean = np.trace(covmean)
        
        return (diff.dot(diff) + np.trace(sigma1) +
                np.trace(sigma2) - 2 * tr_covmean)
    
    def _calculate_feature_distance(self, image1: Image.Image, image2: Image.Image) -> float:
        """
        Calculate feature distance between two individual images.
        Used as a proxy for FID when only single images are available.
        """
        try:
            # Extract features for both images
            features1 = self._extract_features_batch([image1])
            features2 = self._extract_features_batch([image2])
            
            # Calculate Euclidean distance between feature vectors
            diff = features1[0] - features2[0]
            distance = torch.norm(diff).item()
            
            # Scale to make comparable to FID scores (empirically adjusted)
            scaled_distance = distance / 100.0
            
            return float(scaled_distance)
            
        except Exception as e:
            warnings.warn(f"Feature distance calculation failed: {e}")
            return float('nan')
    
    def calculate_fid_from_images(self, real_images: List[Image.Image], 
                                generated_images: List[Image.Image]) -> float:
        """
        Calculate FID between two sets of PIL images using MPS acceleration.
        
        Args:
            real_images: List of PIL Images (reference/clean images)
            generated_images: List of PIL Images (generated/perturbed images)
        
        Returns:
            FID score (lower is better)
        """
        if len(real_images) == 0 or len(generated_images) == 0:
            warnings.warn("Empty image list provided for FID calculation")
            return float('nan')
        
        # For single image pairs, use feature distance instead of full FID
        if len(real_images) == 1 and len(generated_images) == 1:
            return self._calculate_feature_distance(real_images[0], generated_images[0])
        
        if len(real_images) < 2 or len(generated_images) < 2:
            warnings.warn("Too few images for reliable FID calculation, need at least 2 images per set")
            return float('nan')
        
        try:
            print(f"🔍 Extracting features from {len(real_images)} real images...")
            real_features = self._extract_features_batch(real_images)
            
            print(f"🔍 Extracting features from {len(generated_images)} generated images...")
            gen_features = self._extract_features_batch(generated_images)
            
            print("📊 Computing FID statistics...")
            mu_real, sigma_real = self._calculate_fid_statistics(real_features)
            mu_gen, sigma_gen = self._calculate_fid_statistics(gen_features)
            
            print("🧮 Calculating final FID score...")
            fid_score = self._calculate_fid_from_statistics(
                mu_real, sigma_real, mu_gen, sigma_gen
            )
            
            print(f"✅ FID calculation complete: {fid_score:.4f}")
            return float(fid_score)
            
        except Exception as e:
            warnings.warn(f"MPS FID calculation failed: {e}")
            return float('nan')
    
    def calculate_fid_from_directories(self, real_dir: str, generated_dir: str) -> float:
        """Calculate FID between two directories of images."""
        def load_images_from_dir(directory):
            images = []
            image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
            
            for img_path in Path(directory).iterdir():
                if img_path.suffix.lower() in image_extensions:
                    try:
                        img = Image.open(img_path).convert('RGB')
                        images.append(img)
                    except Exception as e:
                        warnings.warn(f"Failed to load image {img_path}: {e}")
            
            return images
        
        real_images = load_images_from_dir(real_dir)
        generated_images = load_images_from_dir(generated_dir)
        
        return self.calculate_fid_from_images(real_images, generated_images)


# Backward compatibility wrapper
class FIDCalculator(MPSFIDCalculator):
    """Backward compatibility wrapper for existing code."""
    def __init__(self, device="auto", batch_size=16):
        super().__init__(device, batch_size)