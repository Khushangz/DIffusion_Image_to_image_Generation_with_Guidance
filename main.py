"""
Diffusion Vision Guidance — Main Entry Point
---------------------------------------------
Visualizes the complete diffusion process: forward noising + reverse denoising.

Author: Khushang Zaveri
Repo: https://github.com/Khushangz/Diffusion_Vision_guidance

Usage:
    python main.py
    
Configuration:
    Edit parameters in src/config.py
"""

from src import Config, DiffusionVisualizer


if __name__ == "__main__":
    config     = Config()
    visualizer = DiffusionVisualizer(config)
    visualizer.run()
