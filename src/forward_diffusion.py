"""
Forward diffusion process (q) — progressive noising of an image.
"""

import cv2
import numpy as np
from .utils import Utils


class ForwardDiffusion:
    """
    Generates visualization frames for the forward diffusion process.
    
    Applies the forward noising equation at evenly-spaced timesteps:
        x_t = √ᾱ_t · x_0 + √(1 - ᾱ_t) · ε
    
    where ᾱ_t is the cumulative product of alphas from the noise schedule.
    """
    
    def __init__(self, scheduler, config, device):
        """
        Args:
            scheduler: Diffusers DDIMScheduler with noise schedule
            config: Config object with STRENGTH, NOISE_FRAMES, IMAGE_SIZE
            device: torch.device
        """
        self.scheduler = scheduler
        self.config    = config
        self.device    = device
    
    def generate_frames(self, image_tensor, noise):
        """
        Generate noising frames from t=0 to t=STRENGTH*1000.
        
        Args:
            image_tensor: Original image as tensor (1, C, H, W)
            noise: Gaussian noise tensor (same shape as image_tensor)
        
        Returns:
            List of RGB numpy arrays (H, W, 3) uint8 with progress overlays
        """
        frames    = []
        t_start   = int(self.config.STRENGTH * 1000)
        timesteps = np.linspace(0, t_start, self.config.NOISE_FRAMES, dtype=int)
        
        for i, t_val in enumerate(timesteps):
            # Get cumulative alpha_bar at timestep t
            alpha_bar = self.scheduler.alphas_cumprod[t_val].item()
            
            # Apply forward diffusion equation
            noised_tensor = (
                (alpha_bar ** 0.5) * image_tensor + 
                ((1 - alpha_bar) ** 0.5) * noise
            )
            
            # Convert to displayable frame
            img   = cv2.resize(
                Utils.tensor_to_numpy(noised_tensor),
                (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
            )
            
            # Add progress overlay
            label = f"Noising  t={t_val}/1000  |  {int(t_val/10)}% noised"
            frame = Utils.add_progress_bar(
                img.copy(), label, i + 1, self.config.NOISE_FRAMES, 
                color=(0, 120, 255)  # Blue
            )
            
            frames.append(frame)
        
        return frames
