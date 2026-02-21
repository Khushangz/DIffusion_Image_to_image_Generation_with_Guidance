"""
Main diffusion visualization pipeline.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler

from .config import Config
from .utils import Utils
from .forward_diffusion import ForwardDiffusion
from .reverse_diffusion import ReverseDiffusion
from .video_builder import VideoBuilder


class DiffusionVisualizer:
    """
    Orchestrates the complete diffusion visualization pipeline.
    
    Pipeline:
    1. Load Stable Diffusion model + DDIM scheduler
    2. Generate forward noising frames (optional, for video)
    3. Run reverse denoising with text guidance (CFG)
    4. Save outputs: final image, comparison, video, preview strip
    """
    
    def __init__(self, config):
        """
        Args:
            config: Config object with all hyperparameters
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype  = torch.float16 if self.device.type == "cuda" else torch.float32
        
        # Create output directory
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        
        # Load Stable Diffusion pipeline
        print(f"[device] {self.device}")
        print(f"[loading] {config.MODEL_ID}...")
        
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            config.MODEL_ID, torch_dtype=self.dtype
        )
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(self.device)
        
        print("[loaded] Ready\n")
    
    def run(self):
        """Execute the full pipeline and save all outputs."""
        
        # ─────────────────────────────────────────────────────────────────────
        # Load input image
        # ─────────────────────────────────────────────────────────────────────
        
        input_img = Image.open(self.config.INPUT_IMAGE).convert("RGB").resize(
            (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
        )
        
        print(f"[input]    {self.config.INPUT_IMAGE}")
        print(f"[prompt]   {self.config.PROMPT}")
        print(f"[strength] {self.config.STRENGTH}")
        print(f"[guidance] {self.config.GUIDANCE_SCALE}\n")
        
        all_frames = []
        
        # ─────────────────────────────────────────────────────────────────────
        # Part 1: Forward noising (video only)
        # ─────────────────────────────────────────────────────────────────────
        
        if self.config.MAKE_VIDEO:
            print("[video] Generating forward noising frames...")
            
            # Convert image to tensor
            original_t = Utils.pil_to_tensor(
                input_img, self.config.IMAGE_SIZE, self.device
            )
            
            # Generate noise
            gen   = torch.Generator(device=self.device).manual_seed(self.config.SEED)
            noise = torch.randn(
                original_t.shape, generator=gen, 
                device=self.device, dtype=original_t.dtype
            )
            
            # Generate noising frames
            forward_diff  = ForwardDiffusion(
                self.pipe.scheduler, self.config, self.device
            )
            noise_frames  = forward_diff.generate_frames(original_t, noise)
            all_frames   += noise_frames
            
            print(f"[video] {len(noise_frames)} noising frames generated")
        
        # ─────────────────────────────────────────────────────────────────────
        # Part 2: Reverse denoising with CFG
        # ─────────────────────────────────────────────────────────────────────
        
        reverse_diff = ReverseDiffusion(self.config) if self.config.MAKE_VIDEO else None
        generator    = torch.Generator(device=self.device).manual_seed(self.config.SEED)
        
        result = self.pipe(
            prompt              = self.config.PROMPT,
            negative_prompt     = self.config.NEGATIVE_PROMPT,
            image               = input_img,
            strength            = self.config.STRENGTH,
            guidance_scale      = self.config.GUIDANCE_SCALE,
            num_inference_steps = self.config.NUM_STEPS,
            generator           = generator,
            callback_on_step_end               = reverse_diff.step_callback if reverse_diff else None,
            callback_on_step_end_tensor_inputs = ["latents"] if reverse_diff else [],
        )
        
        output_img = result.images[0]
        
        if self.config.MAKE_VIDEO:
            all_frames += reverse_diff.frames
            print(f"[video] {len(reverse_diff.frames)} denoising frames captured")
        
        # ─────────────────────────────────────────────────────────────────────
        # Save outputs
        # ─────────────────────────────────────────────────────────────────────
        
        self._save_final_image(output_img)
        self._save_comparison(input_img, output_img)
        
        if self.config.MAKE_VIDEO and all_frames:
            self._save_video(all_frames)
            self._save_preview_strip(input_img, output_img, all_frames, reverse_diff.frames)
        
        print("\n✓ Done")
    
    def _save_final_image(self, output_img):
        """Save the final denoised image."""
        path = os.path.join(self.config.OUTPUT_DIR, "final_output.png")
        output_img.save(path)
        print(f"\n[saved] {path}")
    
    def _save_comparison(self, input_img, output_img):
        """Save side-by-side input vs output comparison."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        fig.suptitle(
            f'"{self.config.PROMPT}"\n'
            f'strength={self.config.STRENGTH}  guidance={self.config.GUIDANCE_SCALE}',
            fontsize=10, fontweight="bold"
        )
        axes[0].imshow(input_img);  axes[0].set_title("Input");  axes[0].axis("off")
        axes[1].imshow(output_img); axes[1].set_title("Output"); axes[1].axis("off")
        
        plt.tight_layout()
        path = os.path.join(self.config.OUTPUT_DIR, "comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[saved] {path}")
        plt.close()
    
    def _save_video(self, all_frames):
        """Build and save the video."""
        video_path = os.path.join(self.config.OUTPUT_DIR, "noise_denoise.mp4")
        VideoBuilder.build(all_frames, video_path, self.config.FPS, self.config.IMAGE_SIZE)
        
        duration = len(all_frames) // self.config.FPS
        print(f"[saved] {video_path}  (~{duration}s at {self.config.FPS}fps)")
    
    def _save_preview_strip(self, input_img, output_img, all_frames, denoise_frames):
        """Save 6-frame keyframe strip."""
        n = len(denoise_frames)
        strip = [
            (np.array(input_img),                   "original"),
            (all_frames[self.config.NOISE_FRAMES-1], "peak noise"),
            (denoise_frames[n // 4],                "25% denoised"),
            (denoise_frames[n // 2],                "50% denoised"),
            (denoise_frames[3*n // 4],              "75% denoised"),
            (np.array(output_img),                  "final"),
        ]
        
        fig, axes = plt.subplots(1, 6, figsize=(22, 4))
        fig.suptitle(
            f'"{self.config.PROMPT}"  |  '
            f'strength={self.config.STRENGTH}  guidance={self.config.GUIDANCE_SCALE}',
            fontsize=10, fontweight="bold"
        )
        
        for ax, (img, label) in zip(axes, strip):
            ax.imshow(img)
            ax.set_title(label, fontsize=9)
            ax.axis("off")
        
        plt.tight_layout()
        path = os.path.join(self.config.OUTPUT_DIR, "preview_strip.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"[saved] {path}")
        plt.close()
