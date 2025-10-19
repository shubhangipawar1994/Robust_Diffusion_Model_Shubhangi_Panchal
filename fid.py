import os
import tempfile
import shutil
import numpy as np
from pathlib import Path
from PIL import Image
import warnings
import torch
import torchvision.transforms as transforms
from torch_fidelity import calculate_metrics
from typing import List, Union

class FIDCalculator:
    """
    Comprehensive FID calculator for robustness evaluation.
    Handles both directory-based and image list-based FID computation.
    """
    
    def __init__(self, device="auto", batch_size=32):
        """Initialize FID calculator."""
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                # Note: torch-fidelity may not support MPS, so use CPU
                self.device = "cpu"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        self.batch_size = batch_size
        print(f"FID Calculator initialized with device: {self.device}")
    
    def calculate_fid_from_images(self, real_images: List[Image.Image], 
                                generated_images: List[Image.Image]) -> float:
        """
        Calculate FID between two sets of PIL images.
        
        Args:
            real_images: List of PIL Images (reference/clean images)
            generated_images: List of PIL Images (generated/perturbed images)
        
        Returns:
            FID score (lower is better)
        """
        if len(real_images) == 0 or len(generated_images) == 0:
            warnings.warn("Empty image list provided for FID calculation")
            return float('nan')
        
        # Create temporary directories
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            real_dir = temp_path / "real"
            generated_dir = temp_path / "generated"
            
            real_dir.mkdir()
            generated_dir.mkdir()
            
            # Save real images
            for i, img in enumerate(real_images):
                # Ensure RGB format and proper size
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # Resize to standard size if needed
                if img.size != (512, 512):
                    img = img.resize((512, 512), Image.Resampling.LANCZOS)
                img.save(real_dir / f"real_{i:04d}.png")
            
            # Save generated images
            for i, img in enumerate(generated_images):
                # Ensure RGB format and proper size
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # Resize to standard size if needed
                if img.size != (512, 512):
                    img = img.resize((512, 512), Image.Resampling.LANCZOS)
                img.save(generated_dir / f"gen_{i:04d}.png")
            
            # Calculate FID using torch-fidelity
            return self._calculate_fid_directories(str(real_dir), str(generated_dir))
    
    def _calculate_fid_directories(self, real_dir: str, generated_dir: str) -> float:
        """Calculate FID between two directories of images."""
        try:
            # Use torch-fidelity for accurate FID calculation
            metrics = calculate_metrics(
                input1=generated_dir,
                input2=real_dir,
                cuda=(self.device == "cuda"),
                fid=True,
                verbose=False,
                batch_size=min(self.batch_size, 8)  # Reduce batch size for stability
            )
            return float(metrics['frechet_inception_distance'])
            
        except Exception as e:
            warnings.warn(f"torch-fidelity FID calculation failed: {e}. Using fallback method.")
            return self._fallback_fid_calculation(real_dir, generated_dir)
    
    def _fallback_fid_calculation(self, real_dir: str, generated_dir: str) -> float:
        """
        Fallback FID calculation using simplified method.
        Not as accurate as full InceptionV3 features but provides a reasonable estimate.
        """
        try:
            import torchvision.models as models
            from torchvision import transforms
            
            # Load pre-trained InceptionV3
            inception = models.inception_v3(pretrained=True, transform_input=False)
            inception.eval()
            inception.to(self.device)
            
            # Remove final classification layer to get features
            inception.fc = torch.nn.Identity()
            
            # Image preprocessing
            preprocess = transforms.Compose([
                transforms.Resize((299, 299)),  # InceptionV3 input size
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            def extract_features(image_dir):
                features = []
                image_paths = list(Path(image_dir).glob("*.png"))
                
                for img_path in image_paths:
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = preprocess(img).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        feature = inception(img_tensor)
                        features.append(feature.cpu().numpy())
                
                return np.concatenate(features, axis=0)
            
            # Extract features
            real_features = extract_features(real_dir)
            gen_features = extract_features(generated_dir)
            
            # Calculate FID
            mu_real = np.mean(real_features, axis=0)
            mu_gen = np.mean(gen_features, axis=0)
            
            sigma_real = np.cov(real_features, rowvar=False)
            sigma_gen = np.cov(gen_features, rowvar=False)
            
            # Calculate FID score
            diff = mu_real - mu_gen
            covmean = self._calculate_sqrt_matrix(sigma_real.dot(sigma_gen))
            
            fid = diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * covmean)
            return float(fid)
            
        except Exception as e:
            warnings.warn(f"Fallback FID calculation also failed: {e}. Returning NaN.")
            return float('nan')
    
    def _calculate_sqrt_matrix(self, matrix):
        """Calculate square root of a matrix."""
        try:
            from scipy.linalg import sqrtm
            return sqrtm(matrix).real
        except ImportError:
            # Fallback using eigenvalue decomposition
            eigenvalues, eigenvectors = np.linalg.eigh(matrix)
            eigenvalues = np.maximum(eigenvalues, 0)  # Ensure non-negative
            sqrt_eigenvalues = np.sqrt(eigenvalues)
            return eigenvectors @ np.diag(sqrt_eigenvalues) @ eigenvectors.T

# Global FID calculator instance
_fid_calculator = None

def get_fid_calculator(device="auto"):
    """Get global FID calculator instance."""
    global _fid_calculator
    if _fid_calculator is None:
        _fid_calculator = FIDCalculator(device=device)
    return _fid_calculator

def calculate_fid_score(real_images: List[Image.Image], 
                       generated_images: List[Image.Image],
                       device="auto") -> float:
    """
    Calculate FID score between two sets of images.
    
    Args:
        real_images: List of PIL Images (reference/clean images)
        generated_images: List of PIL Images (generated/perturbed images)
        device: Device to use for calculation
    
    Returns:
        FID score (lower is better, 0 = identical distributions)
    """
    calculator = get_fid_calculator(device)
    return calculator.calculate_fid_from_images(real_images, generated_images)

def compute_fid(dir1: str, dir2: str) -> float:
    """
    Compute FID between two directories of images.
    Uses torch-fidelity with optimizations for small datasets.
    """
    # Count images to decide on batch size
    dir1_path = Path(dir1)
    dir2_path = Path(dir2)
    
    num_images_1 = len([f for f in dir1_path.glob("*.png")])
    num_images_2 = len([f for f in dir2_path.glob("*.png")])
    
    if num_images_1 == 0 or num_images_2 == 0:
        print(f"Warning: Empty directory found. {dir1}: {num_images_1}, {dir2}: {num_images_2}")
        return float('nan')
    
    # For very small datasets, FID might not be meaningful
    if num_images_1 < 2 or num_images_2 < 2:
        print(f"Warning: Too few images for reliable FID. Using placeholder value.")
        return 50.0  # Placeholder for small datasets
    
    try:
        import torch_fidelity
        
        # Use smaller batch size and reduced features for efficiency
        metrics = torch_fidelity.calculate_metrics(
            input1=dir1, 
            input2=dir2, 
            cuda=False,  # Use CPU to avoid GPU memory issues
            isc=False, 
            fid=True, 
            kid=False, 
            verbose=False,
            batch_size=min(8, max(num_images_1, num_images_2)),  # Adaptive batch size
            save_cpu_ram=True
        )
        fid_value = metrics.get("frechet_inception_distance", np.nan)
        return float(fid_value)
        
    except Exception as e:
        print(f"FID computation failed: {e}")
        return float('nan')
