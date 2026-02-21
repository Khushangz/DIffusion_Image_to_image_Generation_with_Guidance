"""
Utility functions for tensor/image conversions and visualization.
"""

import cv2
import numpy as np
import torch


class Utils:
    """Helper functions for image processing and frame generation."""
    
    @staticmethod
    def tensor_to_numpy(tensor):
        """
        Convert PyTorch tensor to displayable numpy array.
        
        Args:
            tensor: Tensor of shape (1, C, H, W) in range [-1, 1]
        
        Returns:
            Numpy array of shape (H, W, C) in range [0, 255] uint8
        """
        arr = tensor.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        return ((arr + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    
    @staticmethod
    def pil_to_tensor(pil_img, size, device):
        """
        Convert PIL image to PyTorch tensor.
        
        Args:
            pil_img: PIL Image object
            size: Target size (int) for square resize
            device: torch.device
        
        Returns:
            Tensor of shape (1, C, H, W) in range [-1, 1]
        """
        arr = np.array(pil_img.resize((size, size)), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    
    @staticmethod
    def add_progress_bar(frame, label, step, total, color):
        """
        Overlay progress bar and text label on a frame.
        
        Args:
            frame: Numpy array (H, W, 3) uint8
            label: Text string to display
            step: Current step number
            total: Total number of steps
            color: BGR tuple for progress bar color
        
        Returns:
            Frame with overlay applied (modifies in-place)
        """
        H, W = frame.shape[:2]
        bar_width = int(W * step / max(total, 1))
        
        # Dark background bar
        cv2.rectangle(frame, (0, H - 40), (W, H), (20, 20, 20), -1)
        
        # Colored progress fill
        cv2.rectangle(frame, (0, H - 6), (bar_width, H), color, -1)
        
        # Text label
        cv2.putText(
            frame, label, (10, H - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
        )
        
        return frame
