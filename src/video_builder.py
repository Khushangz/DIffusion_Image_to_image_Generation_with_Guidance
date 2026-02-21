"""
Video encoding and export.
"""

import os
import cv2


class VideoBuilder:
    """Combines frames into an MP4 video with h264 encoding."""
    
    @staticmethod
    def build(frames, output_path, fps, frame_size, hold_final_secs=2):
        """
        Write a list of frames to an MP4 file.
        
        Process:
        1. Holds the final frame for N seconds
        2. Writes raw mp4v format
        3. Re-encodes to h264 for browser compatibility
        
        Args:
            frames: List of RGB numpy arrays (H, W, 3) uint8
            output_path: Path to save final .mp4 file
            fps: Frames per second
            frame_size: Width/height of square frames
            hold_final_secs: How long to hold the final frame (default 2s)
        
        Returns:
            output_path (for chaining)
        """
        # Extend frames list with final frame hold
        final_frame = frames[-1]
        for _ in range(fps * hold_final_secs):
            frames.append(final_frame)
        
        # Write to temporary mp4v file
        tmp_path = output_path.replace(".mp4", "_tmp.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(tmp_path, fourcc, fps, (frame_size, frame_size))
        
        for frame in frames:
            # Convert RGB to BGR for OpenCV
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        
        writer.release()
        
        # Re-encode to h264 with yuv420p pixel format (widely compatible)
        os.system(
            f"ffmpeg -y -i {tmp_path} -vcodec libx264 -pix_fmt yuv420p "
            f"{output_path} -loglevel quiet"
        )
        
        # Clean up temporary file
        os.remove(tmp_path)
        
        return output_path
