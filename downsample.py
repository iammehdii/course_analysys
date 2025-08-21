import cv2
import os
from pathlib import Path
import subprocess


def downsample_video_for_gemini(input_path, fps=1, output_path=None, cleanup_original=False):
    """
    Downsample video to specified FPS and audio sample rate for Gemini API optimization.

    Args:
        input_path (str): Path to input video file
        fps (float): Target frames per second (default: 1 for Gemini)
        output_path (str, optional): Path for output video
        cleanup_original (bool): If True, deletes the original file after processing

    Returns:
        str: Path to the downsampled video file, or None if failed
    """

    input_path_obj = Path(input_path)
    if output_path is None:
        temp_dir = input_path_obj.parent
        fps_str = f"{fps}fps" if fps != int(fps) else f"{int(fps)}fps"
        output_path = str(temp_dir / f"{input_path_obj.stem}_{fps_str}{input_path_obj.suffix}")

    try:
        # Step 1: Probe original video (just for logging)
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {input_path}")

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / original_fps if original_fps > 0 else 0
        cap.release()

        print(f"Original: {original_fps:.2f} FPS, {duration:.2f}s, {total_frames} frames")

        # Step 2: Use FFmpeg to:
        #   - Fix FPS (constant 1 fps)
        #   - Re-encode video with H.264
        #   - Downsample audio to 16kHz mono, 32kbps (good enough for speech)
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-vf", f"fps={fps}",
            "-r", str(fps),          # force CFR at 1fps
            "-vsync", "cfr",         # enforce constant frame rate
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-c:a", "aac", "-ar", "8000", "-ac", "1", "-b:a", "16k",
            "-movflags", "+faststart",
            "-metadata", f"title={fps}FPS_16kHz",
            "-metadata", f"comment=Downsampled to {fps}FPS & 16kHz audio for Gemini",
            output_path
        ]


        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {result.stderr}")

        # Step 3: Verify output
        cap_out = cv2.VideoCapture(output_path)
        if not cap_out.isOpened():
            raise RuntimeError("Failed to verify output video")

        out_fps = cap_out.get(cv2.CAP_PROP_FPS)
        out_frames = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_out.release()

        input_size = os.path.getsize(input_path) / (1024 * 1024)
        output_size = os.path.getsize(output_path) / (1024 * 1024)
        reduction = ((input_size - output_size) / input_size) * 100 if input_size > 0 else 0

        print(f"✅ Success: {output_path}")
        print(f"Output: {out_fps:.2f} FPS, {out_frames} frames")
        print(f"File size: {input_size:.1f}MB → {output_size:.1f}MB ({reduction:.1f}% smaller)")

        if cleanup_original:
            try:
                os.remove(input_path)
                print(f"🗑️ Deleted original: {input_path}")
            except Exception as e:
                print(f"⚠️ Warning: could not delete original ({e})")

        return output_path

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        if output_path and os.path.exists(output_path):
            try:
                os.remove(output_path)
            except:
                pass
        return None


if __name__ == "__main__":
    temp_video_path = "shimi_average_speed.mp4"
    new_path = downsample_video_for_gemini(temp_video_path, fps=1, cleanup_original=False)

    if new_path:
        print(f"✅ Ready for Gemini upload: {new_path}")
    else:
        print("❌ Processing failed")
