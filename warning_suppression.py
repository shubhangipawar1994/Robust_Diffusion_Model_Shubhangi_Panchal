"""
Utility to suppress common warnings during robust diffusion experiments.
These warnings often occur due to the nature of adversarial perturbations
and don't indicate actual errors.
"""

import warnings
import numpy as np

def suppress_diffusion_warnings():
    """Suppress common warnings that occur during diffusion model robustness testing."""
    
    # Suppress the specific diffusers RuntimeWarning about invalid values in cast
    warnings.filterwarnings("ignore", message="invalid value encountered in cast", category=RuntimeWarning)
    
    # Suppress numpy warnings for invalid values (common with extreme perturbations)
    warnings.filterwarnings("ignore", message="invalid value encountered", category=RuntimeWarning)
    
    # Suppress warnings about divide by zero (can happen in metric calculations)
    warnings.filterwarnings("ignore", message="divide by zero encountered", category=RuntimeWarning)
    
    # Suppress PIL warnings about truncated images (can happen with corrupted generation)
    warnings.filterwarnings("ignore", message="Truncated", category=UserWarning)
    
    # Suppress torch warnings about non-finite gradients
    warnings.filterwarnings("ignore", message="non-finite", category=UserWarning)

def enable_warnings():
    """Re-enable all warnings."""
    warnings.resetwarnings()