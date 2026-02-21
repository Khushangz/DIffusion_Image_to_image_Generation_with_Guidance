import torch
"""
Reverse diffusion process — denoising with text guidance (CFG).
"""

import cv2
from .utils import Utils


class ReverseDiffusion:
    """
    Captures visualization frames during the reverse denoising process.
    
    Works as a callback for the diffusers pipeline, decoding latents at each
    step and saving them as frames with progress tracking.
    """
    
    def __init__(self, config):
        """
        Args:
            config: Config object with NUM_STEPS, IMAGE_SIZE
        """
        self.config = config
        self.frames = []
    
    def step_callback(self, pipe, step_index, timestep, callback_kwargs):
        """
        Callback invoked by diffusers at each denoising step.
        
        Args:
            pipe: StableDiffusionImg2ImgPipeline instance
            step_index: Current step number (0-indexed)
            timestep: Current timestep value
            callback_kwargs: Dict containing 'latents' tensor
        
        Returns:
            callback_kwargs (unmodified, required by diffusers)
        """
        latents = callback_kwargs["latents"]
        
        # Decode latent to RGB image
        with torch.no_grad():
            decoded = pipe.vae.decode(
                latents / pipe.vae.config.scaling_factor
            ).sample
        
        # Convert to displayable frame
        img   = cv2.resize(
            Utils.tensor_to_numpy(decoded),
            (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
        )
        
        # Add progress overlay
        label = f"Denoising  step {step_index+1}/{self.config.NUM_STEPS}  |  t={timestep}"
        frame = Utils.add_progress_bar(
            img.copy(), label, step_index + 1, self.config.NUM_STEPS,
            color=(0, 200, 100)  # Green
        )
        
        self.frames.append(frame)
        
        # Must return callback_kwargs for diffusers
        return callback_kwargs
