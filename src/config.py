"""
Configuration for diffusion visualization pipeline.
"""

class Config:
    """All hyperparameters and paths in one place."""
    
    # ── Input/Output ──────────────────────────────────────────────────────────
    INPUT_IMAGE     = "/content/your_image.jpg"
    OUTPUT_DIR      = "outputs"
    
    # ── Prompt ────────────────────────────────────────────────────────────────
    PROMPT          = "a dog sitting on a windowsill, photorealistic, soft lighting"
    NEGATIVE_PROMPT = "blurry, low quality, distorted"
    
    # ── Diffusion Parameters ──────────────────────────────────────────────────
    STRENGTH        = 0.75    # Noise level: 0.0 = no change, 1.0 = full regen
    GUIDANCE_SCALE  = 7.5     # Prompt strength: 1 = weak, 7.5 = standard, 15 = strong
    NUM_STEPS       = 50      # Denoising steps (more = better quality)
    SEED            = 42      # Random seed for reproducibility
    
    # ── Image ─────────────────────────────────────────────────────────────────
    IMAGE_SIZE      = 512     # SD v1.5 native resolution
    
    # ── Video ─────────────────────────────────────────────────────────────────
    MAKE_VIDEO      = True    # Set False to skip video generation
    NOISE_FRAMES    = 30      # Frames for forward noising visualization
    FPS             = 8       # Video framerate
    
    # ── Model ─────────────────────────────────────────────────────────────────
    MODEL_ID        = "runwayml/stable-diffusion-v1-5"
