import os
import subprocess
import tempfile
from pathlib import Path
from cog import BasePredictor, Input, Path as CogPath


MODEL_DIR = "train_log"
SCRIPT_PATH = os.path.join(os.path.dirname(__file__), "inference_video.py")


class Predictor(BasePredictor):
    def setup(self):
        """Load the model into memory to make running multiple predictions efficient."""
        if not os.path.exists(MODEL_DIR):
            raise RuntimeError(f"Model directory '{MODEL_DIR}' not found")
        if not os.path.exists(os.path.join(MODEL_DIR, "flownet.pkl")):
            raise RuntimeError("Model weights not found. Check that flownet.pkl is in train_log/")

    def predict(
        self,
        video: CogPath = Input(description="Input video file (MP4, MOV, AVI, etc.)"),
        factor: float = Input(
            default=2.0,
            description="Frame rate multiplication factor. 2 = double FPS, 4 = quadruple FPS.",
        ),
    ) -> CogPath:
        """Run frame interpolation on the input video."""
        input_path = str(video)
        output_dir = tempfile.mkdtemp()
        output_path = os.path.join(output_dir, "output.mp4")

        # Validate factor
        multi = int(factor)
        if multi < 2:
            multi = 2
        if multi > 16:
            multi = 16

        cmd = [
            "python", SCRIPT_PATH,
            "--video", input_path,
            "--multi", str(multi),
            "--output", output_path,
            "--fp16",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(__file__))

        if result.returncode != 0:
            raise RuntimeError(f"Inference failed:\n{result.stderr}\n{result.stdout}")

        # Check for output (audio transfer may rename)
        if not os.path.exists(output_path):
            base = os.path.splitext(output_path)[0]
            alt = f"{base}_noaudio.mp4"
            if os.path.exists(alt):
                output_path = alt
            else:
                raise RuntimeError(f"Output video not found at {output_path}")

        return CogPath(output_path)
