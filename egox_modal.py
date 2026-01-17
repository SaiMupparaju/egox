"""
EgoX Modal Deployment v3 - Full Pipeline with Preprocessing
============================================================
Complete end-to-end pipeline: raw video -> preprocessing -> EgoX inference

Features:
- Automatic preprocessing using COLMAP + Depth-Anything-V2
- Ego prior rendering from 3D point cloud
- Full EgoX inference with Geometry-Guided Attention

Deploy:
    modal deploy egox_modal.py

Run with raw video (auto-preprocess):
    modal run egox_modal.py --video ./my_video.mp4

Run with preprocessed example:
    modal run egox_modal.py --example joker
    modal run egox_modal.py --list-examples

Preprocess only (save for later):
    modal run egox_modal.py --video ./my_video.mp4 --preprocess-only
"""

import modal
from pathlib import Path
import json

# ============================================================================
# Configuration
# ============================================================================

MODELS_DIR = "/models"
CACHE_DIR = "/cache"
DATA_DIR = "/data"
REPO_DIR = "/app/EgoX"
DEPTH_REPO_DIR = "/app/Depth-Anything-V2"
APP_NAME = "egox-inference-v3"

app = modal.App(APP_NAME)

# Persistent volumes
model_volume = modal.Volume.from_name("egox-models", create_if_missing=True)
data_volume = modal.Volume.from_name("egox-data", create_if_missing=True)

# ============================================================================
# Container Image - Full Pipeline with Preprocessing Support
# ============================================================================

egox_image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(
        # Basic tools
        "git", "ffmpeg", "libgl1-mesa-glx", "libglib2.0-0",
        "wget", "curl", "libsm6", "libxext6", "libxrender-dev",
        # OpenGL / rendering dependencies for PyTorch3D
        "libegl1-mesa-dev",
        "libgl1-mesa-dev",
        "xvfb",
        "freeglut3-dev",
        # Build tools for PyTorch3D
        "build-essential",
        "ninja-build",
    )
    # CRITICAL: Install numpy<2 FIRST to avoid torch binary incompatibility
    .pip_install("numpy<2")
    # PyTorch 2.5.1 with CUDA 12.1
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "torchaudio==2.5.1",
        index_url="https://download.pytorch.org/whl/cu121",
    )
    # diffusers 0.34.0 has WanImageToVideoPipeline
    .pip_install(
        "diffusers==0.34.0",
        "transformers==4.47.0",
        "accelerate==0.34.2",
        "safetensors>=0.4.0",
        "peft>=0.13.0",
        "sentencepiece",
    )
    # Video/image processing
    .pip_install(
        "opencv-python-headless",
        "Pillow>=10.0.0",
        "imageio>=2.31.0",
        "imageio-ffmpeg",
    )
    # Utilities
    .pip_install(
        "scipy",
        "einops",
        "tqdm",
        "huggingface_hub>=0.26.0",
        "fastapi",
        "ftfy",
        "decord",
        "omegaconf",
        "wandb",
        "trimesh",
        "pyglet<2",
    )
    # Clone repos
    .run_commands(
        "git clone https://github.com/DAVIAN-Robotics/EgoX.git /app/EgoX",
        "git clone --recursive https://github.com/kdh8156/EgoX-EgoPriorRenderer.git /app/EgoPriorRenderer",
    )
    # Install EgoPriorRenderer dependencies (ViPE + MoGE)
    .run_commands(
        # Install PyTorch3D (required for rendering)
        'pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9" --no-build-isolation',
        # Install MoGE (Microsoft depth estimation)
        "pip install git+https://github.com/microsoft/MoGe.git",
        # Install EgoPriorRenderer
        "cd /app/EgoPriorRenderer && pip install --no-build-isolation -e .",
    )
    .env({
        "PYTHONPATH": "/app/EgoX:/app/EgoPriorRenderer",
        "HF_HOME": CACHE_DIR,
        "TRANSFORMERS_CACHE": CACHE_DIR,
        "DISPLAY": ":99",
        "PYOPENGL_PLATFORM": "egl",
    })
)


# ============================================================================
# Model Download
# ============================================================================

@app.function(
    image=egox_image,
    volumes={MODELS_DIR: model_volume},
    timeout=7200,
)
def download_models():
    """Download Wan2.1-I2V-14B and EgoX LoRA weights"""
    from huggingface_hub import snapshot_download
    import os

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Download base model (~25GB)
    wan_path = f"{MODELS_DIR}/Wan2.1-I2V-14B-480P-Diffusers"
    if not os.path.exists(f"{wan_path}/model_index.json"):
        print("📥 Downloading Wan2.1-I2V-14B (~25GB)...")
        snapshot_download(
            repo_id="Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
            local_dir=wan_path,
            local_dir_use_symlinks=False,
        )
        print("✅ Wan2.1-I2V-14B downloaded")
    else:
        print("✅ Wan2.1-I2V-14B already cached")

    # Download EgoX LoRA weights
    egox_path = f"{MODELS_DIR}/EgoX"
    if not os.path.exists(f"{egox_path}/pytorch_lora_weights.safetensors"):
        print("📥 Downloading EgoX LoRA weights...")
        snapshot_download(
            repo_id="DAVIAN-Robotics/EgoX",
            local_dir=egox_path,
            allow_patterns="*.safetensors",
            local_dir_use_symlinks=False,
        )
        print("✅ EgoX LoRA weights downloaded")
    else:
        print("✅ EgoX LoRA weights already cached")

    # Note: MoGE2 (for depth estimation) is installed via pip in the image
    # and downloads its weights automatically on first use

    model_volume.commit()
    return {
        "status": "success",
        "wan_path": wan_path,
        "egox_path": egox_path,
    }


# ============================================================================
# Setup Example Data from EgoX Repo
# ============================================================================

@app.function(
    image=egox_image,
    volumes={DATA_DIR: data_volume},
    timeout=3600,
)
def setup_example_data():
    """Copy example data from EgoX repo (already has ego_Prior, depth_maps, etc.)"""
    import shutil
    import os

    example_src = f"{REPO_DIR}/example"
    example_dst = f"{DATA_DIR}/example"

    if not os.path.exists(example_dst):
        print("📥 Copying example data from EgoX repo...")
        shutil.copytree(example_src, example_dst)
        print("✅ Example data copied")
    else:
        print("✅ Example data already present")

    # List available examples
    available = []
    
    # Check in_the_wild examples
    itw_path = f"{example_dst}/in_the_wild/videos"
    if os.path.exists(itw_path):
        for name in os.listdir(itw_path):
            video_dir = os.path.join(itw_path, name)
            if os.path.isdir(video_dir):
                has_exo = os.path.exists(os.path.join(video_dir, "exo.mp4"))
                has_ego_prior = os.path.exists(os.path.join(video_dir, "ego_Prior.mp4"))
                available.append({
                    "name": name,
                    "type": "in_the_wild",
                    "has_exo": has_exo,
                    "has_ego_prior": has_ego_prior,
                    "ready": has_exo and has_ego_prior
                })

    data_volume.commit()
    return {"status": "success", "examples": available}


# ============================================================================
# Video Preprocessing - Using EgoPriorRenderer (ViPE + MoGE)
# ============================================================================

EGOPRIOR_DIR = "/app/EgoPriorRenderer"


@app.function(
    image=egox_image,
    gpu="A100-80GB",
    volumes={MODELS_DIR: model_volume, DATA_DIR: data_volume},
    timeout=7200,  # 2 hours for preprocessing
)
def preprocess_video(
    video_bytes: bytes,
    video_name: str,
    num_frames: int = 49,
) -> dict:
    """
    Preprocess a raw video using the EXACT EgoPriorRenderer pipeline.

    Uses ViPE (Video Pose Engine) + MoGE2 (Microsoft depth estimation)
    exactly as specified in the EgoX paper.

    Pipeline:
    1. Save and resize video to EgoX resolution (784x448)
    2. Run ViPE inference (depth + pose estimation via MoGE2)
    3. Convert depth maps to .npy format
    4. Render ego_Prior.mp4 using point cloud rendering

    NO FALLBACKS - if something fails, it fails.
    """
    import subprocess
    import os
    import cv2
    import numpy as np
    import shutil

    # EgoX expected resolutions
    EXO_WIDTH, EXO_HEIGHT = 784, 448
    EGO_WIDTH, EGO_HEIGHT = 448, 448

    # Setup directory structure matching EgoX expectations
    preprocess_root = f"{DATA_DIR}/preprocessed"
    video_dir = f"{preprocess_root}/videos/{video_name}"
    depth_dir = f"{preprocess_root}/depth_maps/{video_name}"
    vipe_results_dir = f"{DATA_DIR}/vipe_results/{video_name}"

    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(vipe_results_dir, exist_ok=True)

    # Save input video
    raw_video_path = f"{video_dir}/raw_input.mp4"
    with open(raw_video_path, "wb") as f:
        f.write(video_bytes)
    print(f"📹 Saved input video: {raw_video_path}")

    # =========================================================================
    # Step 1: Resize video to EgoX resolution (784x448)
    # =========================================================================
    print(f"\n🎬 Step 1: Resizing video to {EXO_WIDTH}x{EXO_HEIGHT}...")

    exo_video_path = f"{video_dir}/exo.mp4"

    # Get video info
    cap = cv2.VideoCapture(raw_video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"   Original: {orig_width}x{orig_height}, {total_frames} frames, {fps:.1f} fps")
    print(f"   Target: {EXO_WIDTH}x{EXO_HEIGHT}, {num_frames} frames")

    # Use ffmpeg to resize and extract frames
    result = subprocess.run([
        "ffmpeg", "-y",
        "-i", raw_video_path,
        "-vf", f"scale={EXO_WIDTH}:{EXO_HEIGHT},fps={fps}",
        "-frames:v", str(num_frames),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        exo_video_path
    ], capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg resize failed: {result.stderr}")

    print(f"   ✅ Created resized exo video: {exo_video_path}")

    # =========================================================================
    # Step 2: Run ViPE inference (MoGE2 depth + pose estimation)
    # =========================================================================
    print(f"\n🔬 Step 2: Running ViPE inference (MoGE2 depth estimation)...")

    # Start Xvfb for headless rendering
    import time as time_module
    xvfb_proc = subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1920x1080x24"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time_module.sleep(1)
    os.environ["DISPLAY"] = ":99"

    # Run ViPE using the EgoPriorRenderer scripts
    # The "lyra" pipeline uses MoGE2 for depth estimation
    vipe_cmd = [
        "python", f"{EGOPRIOR_DIR}/scripts/infer_vipe.py",
        "--input_video", exo_video_path,
        "--output_dir", vipe_results_dir,
        "--pipeline", "lyra",  # Uses MoGE2
        "--num_frames", str(num_frames),
    ]

    print(f"   Running: {' '.join(vipe_cmd)}")

    result = subprocess.run(
        vipe_cmd,
        cwd=EGOPRIOR_DIR,
        capture_output=False,  # Stream output
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"ViPE inference failed with exit code {result.returncode}")

    print(f"   ✅ ViPE inference complete")

    # =========================================================================
    # Step 3: Convert depth maps to .npy format
    # =========================================================================
    print(f"\n📊 Step 3: Converting depth maps to .npy format...")

    depth_convert_cmd = [
        "python", f"{EGOPRIOR_DIR}/scripts/convert_depth_zip_to_npy.py",
        "--depth_path", f"{vipe_results_dir}/depth",
        "--egox_depthmaps_path", depth_dir,
    ]

    print(f"   Running: {' '.join(depth_convert_cmd)}")

    result = subprocess.run(
        depth_convert_cmd,
        cwd=EGOPRIOR_DIR,
        capture_output=False,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Depth conversion failed with exit code {result.returncode}")

    # Verify depth maps exist
    depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith('.npy')])
    if not depth_files:
        raise RuntimeError(f"No depth maps created in {depth_dir}")

    print(f"   ✅ Created {len(depth_files)} depth maps")

    # =========================================================================
    # Step 4: Render ego_Prior.mp4 using point cloud rendering
    # =========================================================================
    print(f"\n🎨 Step 4: Rendering ego_Prior.mp4...")

    ego_prior_path = f"{video_dir}/ego_Prior.mp4"

    render_cmd = [
        "python", f"{EGOPRIOR_DIR}/scripts/render_vipe_pointcloud.py",
        "--input_dir", vipe_results_dir,
        "--out_dir", video_dir,
        "--start_frame", "0",
        "--end_frame", str(num_frames),
        "--point_size", "5.0",
        "--fish_eye_rendering",
        "--use_mean_bg",
        "--output_video_name", "ego_Prior.mp4",
        "--output_resolution", f"{EGO_WIDTH}x{EGO_HEIGHT}",
    ]

    print(f"   Running: {' '.join(render_cmd)}")

    result = subprocess.run(
        render_cmd,
        cwd=EGOPRIOR_DIR,
        capture_output=False,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Ego prior rendering failed with exit code {result.returncode}")

    if not os.path.exists(ego_prior_path):
        raise RuntimeError(f"ego_Prior.mp4 not created at {ego_prior_path}")

    print(f"   ✅ Created ego_Prior.mp4")

    # =========================================================================
    # Step 5: Create meta.json for inference
    # =========================================================================
    print(f"\n📝 Step 5: Creating meta.json...")

    # Load camera parameters from ViPE output if available
    camera_intrinsics = None
    camera_extrinsics = None

    vipe_meta_path = f"{vipe_results_dir}/camera_params.json"
    if os.path.exists(vipe_meta_path):
        with open(vipe_meta_path, 'r') as f:
            vipe_meta = json.load(f)
            camera_intrinsics = vipe_meta.get("intrinsics")
            camera_extrinsics = vipe_meta.get("extrinsics")

    meta = {
        "test_datasets": [{
            "exo_path": exo_video_path,
            "ego_prior_path": ego_prior_path,
            "prompt": "[Exo view]\nThird-person view.\n\n[Ego view]\nFirst-person perspective.",
        }]
    }

    # Add camera params if available
    if camera_intrinsics:
        meta["test_datasets"][0]["camera_intrinsics"] = camera_intrinsics
    if camera_extrinsics:
        meta["test_datasets"][0]["camera_extrinsics"] = camera_extrinsics

    meta_path = f"{video_dir}/meta.json"
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    # Commit data to volume
    data_volume.commit()

    print(f"\n✅ Preprocessing complete!")
    print(f"   exo_path: {exo_video_path}")
    print(f"   ego_prior_path: {ego_prior_path}")
    print(f"   depth_dir: {depth_dir} ({len(depth_files)} files)")
    print(f"   meta_path: {meta_path}")

    return {
        "status": "success",
        "video_name": video_name,
        "output_dir": video_dir,
        "exo_path": exo_video_path,
        "ego_prior_path": ego_prior_path,
        "depth_dir": depth_dir,
        "meta_path": meta_path,
        "num_frames": num_frames,
    }


# ============================================================================
# End-to-End: Preprocess + Inference
# ============================================================================

@app.function(
    image=egox_image,
    gpu="A100-80GB",
    volumes={MODELS_DIR: model_volume, DATA_DIR: data_volume},
    timeout=10800,  # 3 hours total
)
def process_video_end_to_end(
    video_bytes: bytes,
    video_name: str,
    num_frames: int = 49,
    seed: int = 42,
    use_gga: bool = True,
) -> bytes:
    """
    Complete end-to-end processing: preprocess raw video, then run EgoX inference.
    """
    import subprocess
    import os
    import tempfile

    print("=" * 60)
    print("🎬 EgoX End-to-End Processing")
    print("=" * 60)

    # Step 1: Preprocess
    print("\n📦 Phase 1: Preprocessing")
    preprocess_result = preprocess_video.local(
        video_bytes=video_bytes,
        video_name=video_name,
        num_frames=num_frames,
    )

    output_dir = preprocess_result["output_dir"]
    exo_path = preprocess_result["exo_path"]
    ego_prior_path = preprocess_result["ego_prior_path"]
    depth_dir = preprocess_result["depth_dir"]

    # Step 2: Run inference
    print("\n🚀 Phase 2: EgoX Inference")

    model_path = f"{MODELS_DIR}/Wan2.1-I2V-14B-480P-Diffusers"
    lora_path = f"{MODELS_DIR}/EgoX/pytorch_lora_weights.safetensors"

    with tempfile.TemporaryDirectory() as tmpdir:
        # EgoX infer.py reads all paths from meta_data_file JSON
        # Create meta.json with correct paths and camera parameters

        # EgoX expected resolutions: exo=784x448, ego=448x448
        EXO_WIDTH, EXO_HEIGHT = 784, 448
        EGO_WIDTH, EGO_HEIGHT = 448, 448

        # Camera intrinsics for exo camera (784x448)
        exo_focal_length = EXO_WIDTH * 0.8
        exo_cx, exo_cy = EXO_WIDTH / 2, EXO_HEIGHT / 2
        camera_intrinsics = [
            [exo_focal_length, 0, exo_cx],
            [0, exo_focal_length, exo_cy],
            [0, 0, 1]
        ]

        # Camera intrinsics for ego camera (448x448)
        ego_focal_length = EGO_WIDTH * 0.8
        ego_cx, ego_cy = EGO_WIDTH / 2, EGO_HEIGHT / 2
        ego_intrinsics = [
            [ego_focal_length, 0, ego_cx],
            [0, ego_focal_length, ego_cy],
            [0, 0, 1]
        ]

        # For fixed camera: identity extrinsics (camera at origin)
        camera_extrinsics = [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0]
        ]

        # Ego camera parameters - estimated extrinsics per frame
        # Simple forward trajectory for ego camera
        ego_extrinsics = []
        for i in range(num_frames):
            t = i / max(num_frames - 1, 1)
            # Slight forward movement for ego camera
            ego_ext = [
                [1, 0, 0, t * 0.5],
                [0, 1, 0, 0],
                [0, 0, 1, -2 + t * 0.5]
            ]
            ego_extrinsics.append(ego_ext)

        meta_path = f"{tmpdir}/meta.json"
        meta_data = {
            "test_datasets": [{
                "exo_path": exo_path,
                "ego_prior_path": ego_prior_path,
                "prompt": "[Exo view]\nThird-person view.\n\n[Ego view]\nFirst-person perspective.",
                "camera_extrinsics": camera_extrinsics,
                "camera_intrinsics": camera_intrinsics,
                "ego_extrinsics": ego_extrinsics,
                "ego_intrinsics": ego_intrinsics,  # 448x448 ego camera
            }]
        }
        with open(meta_path, 'w') as f:
            json.dump(meta_data, f, indent=2)

        out_dir = f"{tmpdir}/results"
        os.makedirs(out_dir, exist_ok=True)

        # Debug: Verify depth maps exist before inference
        print(f"\n   📁 Verifying preprocessed data:")
        print(f"      exo_path: {exo_path}")
        print(f"      ego_prior_path: {ego_prior_path}")
        print(f"      depth_dir: {depth_dir}")

        # Check exo video exists
        if os.path.exists(exo_path):
            print(f"      ✅ exo video exists")
        else:
            print(f"      ❌ exo video NOT FOUND")

        # Check ego_prior exists
        if os.path.exists(ego_prior_path):
            print(f"      ✅ ego_prior exists")
        else:
            print(f"      ❌ ego_prior NOT FOUND")

        # Check depth maps - this is what EgoX will look for
        # EgoX calculates: depth_root = "/".join(exo_path.split('/')[:3])
        # And: take_name = exo_path.split('/')[-2]
        # Then looks for: depth_root/depth_maps/take_name/*.npy
        calc_depth_root = "/".join(exo_path.split('/')[:3])
        calc_take_name = exo_path.split('/')[-2]
        calc_depth_path = f"{calc_depth_root}/depth_maps/{calc_take_name}"

        print(f"      EgoX depth_root: {calc_depth_root}")
        print(f"      EgoX take_name: {calc_take_name}")
        print(f"      EgoX depth path: {calc_depth_path}")

        if os.path.exists(calc_depth_path):
            depth_files = sorted([f for f in os.listdir(calc_depth_path) if f.endswith('.npy')])
            print(f"      ✅ depth dir exists with {len(depth_files)} .npy files")
            if depth_files:
                print(f"         First: {depth_files[0]}, Last: {depth_files[-1]}")
        else:
            print(f"      ❌ depth dir NOT FOUND at {calc_depth_path}")
            # List what IS in the parent directory
            parent = os.path.dirname(calc_depth_path)
            if os.path.exists(parent):
                print(f"         Contents of {parent}: {os.listdir(parent)}")
            else:
                print(f"         Parent {parent} also doesn't exist!")
                # Check preprocess_root
                preprocess_root = "/data/preprocessed"
                if os.path.exists(preprocess_root):
                    print(f"         Contents of {preprocess_root}: {os.listdir(preprocess_root)}")

        # Build command - only use arguments that infer.py accepts
        cmd = [
            "python3", f"{REPO_DIR}/infer.py",
            "--meta_data_file", meta_path,
            "--model_path", model_path,
            "--lora_path", lora_path,
            "--lora_rank", "256",
            "--out", out_dir,
            "--seed", str(seed),
            "--in_the_wild",
        ]

        if use_gga:
            cmd.append("--use_GGA")

        print(f"   Running inference...")
        print(f"   GGA: {use_gga}")
        print(f"   Seed: {seed}")
        print(f"   Command: {' '.join(cmd)}")
        print(f"\n" + "="*60)
        print("   INFERENCE OUTPUT (streaming):")
        print("="*60)

        # Stream output in real-time so user can see progress
        result = subprocess.run(cmd, cwd=REPO_DIR, capture_output=False, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"EgoX inference failed with exit code {result.returncode}")

        # Find output
        output_files = list(Path(out_dir).glob("**/*.mp4"))
        if not output_files:
            raise RuntimeError(f"No output video found in {out_dir}")

        output_path = output_files[0]
        print(f"   ✅ Generated: {output_path}")

        with open(output_path, "rb") as f:
            return f.read()


# ============================================================================
# EgoX Inference - Using Actual infer.py
# ============================================================================

@app.function(
    image=egox_image,
    gpu="A100-80GB",
    volumes={MODELS_DIR: model_volume, DATA_DIR: data_volume},
    timeout=3600,
)
def run_egox_inference(
    example_name: str,
    seed: int = 42,
    use_gga: bool = True,
    cos_sim_scaling_factor: float = 3.0,
) -> bytes:
    """
    Run EgoX inference using the actual infer.py script.

    This properly uses:
    - Geometry-Guided Attention (GGA) - if depth maps available
    - Ego prior conditioning (the 3D-rendered video!)
    - LoRA weights with rank 256
    - Depth maps and camera parameters
    """
    import subprocess
    import os
    import tempfile

    # Paths
    model_path = f"{MODELS_DIR}/Wan2.1-I2V-14B-480P-Diffusers"
    lora_path = f"{MODELS_DIR}/EgoX/pytorch_lora_weights.safetensors"
    example_base = f"{DATA_DIR}/example/in_the_wild"

    # Check paths exist
    video_dir = f"{example_base}/videos/{example_name}"
    if not os.path.exists(video_dir):
        available = os.listdir(f"{example_base}/videos") if os.path.exists(f"{example_base}/videos") else []
        raise ValueError(f"Example '{example_name}' not found. Available: {available}")

    exo_path = f"{video_dir}/exo.mp4"
    ego_prior_path = f"{video_dir}/ego_Prior.mp4"
    meta_path = f"{example_base}/meta.json"

    if not os.path.exists(exo_path):
        raise ValueError(f"Missing exo.mp4 in {video_dir}")
    if not os.path.exists(ego_prior_path):
        raise ValueError(f"Missing ego_Prior.mp4 in {video_dir}. Need to run preprocessing!")

    # Check if depth maps exist for GGA
    # EgoX looks for depth maps at: {depth_root}/depth_maps/{take_name}/
    # Where depth_root = first 3 path components of exo_path
    depth_root = "/".join(exo_path.split('/')[:3])
    take_name = exo_path.split('/')[-2]
    depth_map_dir = f"{depth_root}/depth_maps/{take_name}"

    depth_maps_exist = False
    if os.path.exists(depth_map_dir):
        depth_files = [f for f in os.listdir(depth_map_dir) if f.endswith('.npy')]
        depth_maps_exist = len(depth_files) > 0
        if depth_maps_exist:
            print(f"   Found {len(depth_files)} depth maps at {depth_map_dir}")

    if use_gga and not depth_maps_exist:
        print(f"   ⚠️  No depth maps found at {depth_map_dir}")
        print(f"   ⚠️  Disabling GGA (Geometry-Guided Attention)")
        use_gga = False

    with tempfile.TemporaryDirectory() as tmpdir:
        # Load full dataset entry from meta.json (includes camera params)
        dataset_entry = {
            "exo_path": exo_path,
            "ego_prior_path": ego_prior_path,
            "prompt": "[Exo view]\nThird-person view.\n\n[Ego view]\nFirst-person perspective.",
        }

        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
                for dataset in meta.get("test_datasets", []):
                    if example_name in dataset.get("exo_path", ""):
                        # Copy all fields from original meta (camera params, prompt, etc.)
                        dataset_entry = dataset.copy()
                        # Override paths to use absolute paths
                        dataset_entry["exo_path"] = exo_path
                        dataset_entry["ego_prior_path"] = ego_prior_path
                        break

        # EgoX infer.py reads paths from meta_data_file JSON
        inference_meta_path = f"{tmpdir}/meta.json"
        inference_meta = {
            "test_datasets": [dataset_entry]
        }
        with open(inference_meta_path, 'w') as f:
            json.dump(inference_meta, f, indent=2)

        out_dir = f"{tmpdir}/results"
        os.makedirs(out_dir, exist_ok=True)

        # Build command - only use arguments that infer.py accepts
        cmd = [
            "python3", f"{REPO_DIR}/infer.py",
            "--meta_data_file", inference_meta_path,
            "--model_path", model_path,
            "--lora_path", lora_path,
            "--lora_rank", "256",
            "--out", out_dir,
            "--seed", str(seed),
            "--cos_sim_scaling_factor", str(cos_sim_scaling_factor),
            "--in_the_wild",
        ]

        if use_gga:
            cmd.append("--use_GGA")

        print(f"🚀 Running EgoX inference...")
        print(f"   Example: {example_name}")
        print(f"   GGA: {use_gga}")
        print(f"   Seed: {seed}")
        print(f"   Exo: {exo_path}")
        print(f"   Ego Prior: {ego_prior_path}")
        print(f"\n" + "="*60)
        print("   INFERENCE OUTPUT (streaming):")
        print("="*60)

        # Stream output in real-time
        result = subprocess.run(cmd, cwd=REPO_DIR, capture_output=False, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"EgoX inference failed with code {result.returncode}")
        
        # Find output
        output_files = list(Path(out_dir).glob("**/*.mp4"))
        if not output_files:
            # List what's in the output dir for debugging
            all_files = list(Path(out_dir).glob("**/*"))
            raise RuntimeError(f"No output .mp4 found. Files in {out_dir}: {all_files}")
        
        output_path = output_files[0]
        print(f"✅ Generated: {output_path}")
        
        with open(output_path, "rb") as f:
            return f.read()


# ============================================================================
# Run Inference on Preprocessed Data (from local EgoPriorRenderer)
# ============================================================================

@app.function(
    image=egox_image,
    gpu="A100-80GB",
    volumes={MODELS_DIR: model_volume, DATA_DIR: data_volume},
    timeout=3600,
)
def run_inference_preprocessed(
    exo_video_bytes: bytes,
    ego_prior_bytes: bytes,
    depth_maps_bytes: dict[str, bytes],  # filename -> bytes mapping
    video_name: str,
    prompt: str = None,
    camera_intrinsics: list = None,
    camera_extrinsics: list = None,
    ego_intrinsics: list = None,
    ego_extrinsics: list = None,
    seed: int = 42,
    use_gga: bool = True,
) -> bytes:
    """
    Run EgoX inference on preprocessed data created locally with EgoPriorRenderer.

    Expected inputs (all created by EgoPriorRenderer):
    - exo_video_bytes: The exocentric video (784x448, 49 frames)
    - ego_prior_bytes: The ego_Prior.mp4 rendered video (448x448, 49 frames)
    - depth_maps_bytes: Dict of {filename: bytes} for .npy depth maps
    - video_name: Name for this video (used for directory structure)
    - prompt: Optional text prompt (default provided)
    - camera_intrinsics/extrinsics: Optional camera parameters for GGA
    - seed: Random seed
    - use_gga: Whether to use Geometry-Guided Attention (requires depth maps)

    Returns: Generated egocentric video as bytes
    """
    import subprocess
    import os
    import tempfile
    import numpy as np

    print("=" * 60)
    print("🎬 EgoX Inference on Preprocessed Data")
    print("=" * 60)

    # Setup directory structure matching EgoX expectations
    # EgoX expects: depth_root = first 3 path components of exo_path
    # And looks for depth at: {depth_root}/depth_maps/{take_name}/*.npy
    preprocess_root = f"{DATA_DIR}/preprocessed"
    video_dir = f"{preprocess_root}/videos/{video_name}"
    depth_dir = f"{preprocess_root}/depth_maps/{video_name}"

    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    # Save exo video
    exo_path = f"{video_dir}/exo.mp4"
    with open(exo_path, "wb") as f:
        f.write(exo_video_bytes)
    print(f"📹 Saved exo video: {exo_path} ({len(exo_video_bytes) / 1024 / 1024:.2f} MB)")

    # Save ego_Prior video
    ego_prior_path = f"{video_dir}/ego_Prior.mp4"
    with open(ego_prior_path, "wb") as f:
        f.write(ego_prior_bytes)
    print(f"🎥 Saved ego_Prior: {ego_prior_path} ({len(ego_prior_bytes) / 1024 / 1024:.2f} MB)")

    # Save depth maps
    print(f"🌊 Saving {len(depth_maps_bytes)} depth maps...")
    for filename, data in depth_maps_bytes.items():
        depth_path = f"{depth_dir}/{filename}"
        with open(depth_path, "wb") as f:
            f.write(data)

    # Verify depth maps
    depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith('.npy')])
    print(f"   Saved {len(depth_files)} depth maps to {depth_dir}")

    if use_gga and len(depth_files) == 0:
        print("   ⚠️ No depth maps provided, disabling GGA")
        use_gga = False

    # Paths for inference
    model_path = f"{MODELS_DIR}/Wan2.1-I2V-14B-480P-Diffusers"
    lora_path = f"{MODELS_DIR}/EgoX/pytorch_lora_weights.safetensors"

    with tempfile.TemporaryDirectory() as tmpdir:
        # Build meta.json
        default_prompt = "[Exo view]\nThird-person view of the scene.\n\n[Ego view]\nFirst-person perspective of the action."

        dataset_entry = {
            "exo_path": exo_path,
            "ego_prior_path": ego_prior_path,
            "prompt": prompt or default_prompt,
        }

        # Add camera parameters if provided
        if camera_intrinsics:
            dataset_entry["camera_intrinsics"] = camera_intrinsics
        if camera_extrinsics:
            dataset_entry["camera_extrinsics"] = camera_extrinsics
        if ego_intrinsics:
            dataset_entry["ego_intrinsics"] = ego_intrinsics
        if ego_extrinsics:
            dataset_entry["ego_extrinsics"] = ego_extrinsics

        meta_path = f"{tmpdir}/meta.json"
        meta_data = {"test_datasets": [dataset_entry]}
        with open(meta_path, 'w') as f:
            json.dump(meta_data, f, indent=2)

        print(f"\n📝 Created meta.json:")
        print(f"   exo_path: {exo_path}")
        print(f"   ego_prior_path: {ego_prior_path}")
        print(f"   depth_maps: {len(depth_files)} files")
        print(f"   GGA: {use_gga}")

        # Verify EgoX can find the depth maps
        calc_depth_root = "/".join(exo_path.split('/')[:3])
        calc_take_name = exo_path.split('/')[-2]
        calc_depth_path = f"{calc_depth_root}/depth_maps/{calc_take_name}"
        print(f"\n   EgoX depth lookup:")
        print(f"      depth_root: {calc_depth_root}")
        print(f"      take_name: {calc_take_name}")
        print(f"      expected path: {calc_depth_path}")
        if os.path.exists(calc_depth_path):
            found_files = [f for f in os.listdir(calc_depth_path) if f.endswith('.npy')]
            print(f"      ✅ Found {len(found_files)} .npy files")
        else:
            print(f"      ❌ Path not found!")

        out_dir = f"{tmpdir}/results"
        os.makedirs(out_dir, exist_ok=True)

        # Build inference command
        cmd = [
            "python3", f"{REPO_DIR}/infer.py",
            "--meta_data_file", meta_path,
            "--model_path", model_path,
            "--lora_path", lora_path,
            "--lora_rank", "256",
            "--out", out_dir,
            "--seed", str(seed),
            "--in_the_wild",
        ]

        if use_gga:
            cmd.append("--use_GGA")

        print(f"\n🚀 Running EgoX inference...")
        print(f"   GGA: {use_gga}")
        print(f"   Seed: {seed}")
        print(f"\n" + "=" * 60)
        print("   INFERENCE OUTPUT:")
        print("=" * 60)

        result = subprocess.run(cmd, cwd=REPO_DIR, capture_output=False, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"EgoX inference failed with exit code {result.returncode}")

        # Find output
        output_files = list(Path(out_dir).glob("**/*.mp4"))
        if not output_files:
            all_files = list(Path(out_dir).glob("**/*"))
            raise RuntimeError(f"No output .mp4 found. Files in {out_dir}: {all_files}")

        output_path = output_files[0]
        print(f"\n✅ Generated: {output_path}")

        with open(output_path, "rb") as f:
            return f.read()


# ============================================================================
# Direct Repo Test - Run exactly like the EgoX repo scripts
# ============================================================================

@app.function(
    image=egox_image,
    gpu="A100-80GB",
    volumes={MODELS_DIR: model_volume, DATA_DIR: data_volume},
    timeout=3600,
)
def run_repo_example_direct(
    seed: int = 42,
    use_gga: bool = False,  # Default to False since repo examples may not have depth maps
    example_name: str = "joker",  # Which example to run (joker, ironman, hulk_blackwidow, tabletennis)
) -> bytes:
    """
    Run EgoX inference on ONE of the repo's sample videos.
    Uses the repo's example data with relative paths.
    """
    import subprocess
    import os
    import tempfile

    model_path = f"{MODELS_DIR}/Wan2.1-I2V-14B-480P-Diffusers"
    lora_path = f"{MODELS_DIR}/EgoX/pytorch_lora_weights.safetensors"

    # Check what examples are available
    print("📋 Checking repo example data...")
    example_videos_dir = f"{REPO_DIR}/example/in_the_wild/videos"
    if os.path.exists(example_videos_dir):
        examples = os.listdir(example_videos_dir)
        print(f"   Available examples: {examples}")
        for ex in examples:
            ex_dir = f"{example_videos_dir}/{ex}"
            has_exo = os.path.exists(f"{ex_dir}/exo.mp4")
            has_ego = os.path.exists(f"{ex_dir}/ego_Prior.mp4")
            status = "✓" if ex == example_name else " "
            print(f"   [{status}] {ex}: exo.mp4={has_exo}, ego_Prior.mp4={has_ego}")
    else:
        print(f"   ⚠️  Example videos dir not found: {example_videos_dir}")

    # Check for depth maps
    depth_maps_dir = f"{REPO_DIR}/example/in_the_wild/depth_maps"
    if os.path.exists(depth_maps_dir):
        depth_examples = os.listdir(depth_maps_dir)
        print(f"   Depth maps available for: {depth_examples}")
    else:
        print(f"   ⚠️  No depth_maps directory in repo (GGA will be disabled)")
        use_gga = False

    # Load repo's meta.json and extract ONLY the requested example
    repo_meta_path = f"{REPO_DIR}/example/in_the_wild/meta.json"
    if not os.path.exists(repo_meta_path):
        raise FileNotFoundError(f"Repo meta.json not found at {repo_meta_path}")

    with open(repo_meta_path, 'r') as f:
        full_meta = json.load(f)

    # Find the specific example
    selected_dataset = None
    for dataset in full_meta.get("test_datasets", []):
        if example_name in dataset.get("exo_path", ""):
            selected_dataset = dataset
            break

    if not selected_dataset:
        raise ValueError(f"Example '{example_name}' not found in repo meta.json")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a meta.json with ONLY the selected example
        single_meta_path = f"{tmpdir}/meta.json"
        single_meta = {"test_datasets": [selected_dataset]}
        with open(single_meta_path, 'w') as f:
            json.dump(single_meta, f, indent=2)

        out_dir = f"{tmpdir}/results"
        os.makedirs(out_dir, exist_ok=True)

        # Run from REPO_DIR so relative paths work
        cmd = [
            "python3", "infer.py",
            "--meta_data_file", single_meta_path,
            "--model_path", model_path,
            "--lora_path", lora_path,
            "--lora_rank", "256",
            "--out", out_dir,
            "--seed", str(seed),
            "--in_the_wild",
        ]

        if use_gga:
            cmd.append("--use_GGA")

        print(f"\n🚀 Running EgoX inference on '{example_name}'...")
        print(f"   Working dir: {REPO_DIR}")
        print(f"   Example: {example_name} (1 video only)")
        print(f"   GGA: {use_gga}")
        print(f"   Seed: {seed}")
        print(f"\n" + "="*60)
        print("   INFERENCE OUTPUT (streaming):")
        print("="*60)

        # Stream output in real-time
        result = subprocess.run(cmd, cwd=REPO_DIR, capture_output=False, text=True)

        if result.returncode != 0:
            raise RuntimeError(f"EgoX inference failed with code {result.returncode}")

        # Find output
        output_files = list(Path(out_dir).glob("**/*.mp4"))
        if not output_files:
            all_files = list(Path(out_dir).glob("**/*"))
            raise RuntimeError(f"No output .mp4 found. Files in {out_dir}: {all_files}")

        # Return first output (there may be multiple if meta.json has multiple entries)
        output_path = output_files[0]
        print(f"✅ Generated: {output_path}")
        print(f"   Total outputs: {len(output_files)}")

        with open(output_path, "rb") as f:
            return f.read()


# ============================================================================
# Local Entry Point
# ============================================================================

@app.local_entrypoint()
def main(
    # Raw video input (auto-preprocesses)
    video: str = None,
    preprocess_only: bool = False,
    # Preprocessed data input (from local EgoPriorRenderer)
    preprocessed_dir: str = None,
    # Preprocessed example input
    example: str = None,
    list_examples: bool = False,
    # Direct repo test
    test_repo: bool = False,
    # Common options
    seed: int = 42,
    output_path: str = None,
    no_gga: bool = False,
    num_frames: int = 49,
):
    """
    Run EgoX inference on raw video or preprocessed examples.

    Usage:
        # Test with repo's sample videos (joker, ironman, etc.):
        modal run egox_modal.py --test-repo

        # Run on locally preprocessed data (from EgoPriorRenderer):
        modal run egox_modal.py --preprocessed-dir ./my_preprocessed_video/

        # Process raw video (auto-preprocess + inference):
        modal run egox_modal.py --video ./my_video.mp4

        # Run on preprocessed example:
        modal run egox_modal.py --example joker

        # List available examples:
        modal run egox_modal.py --list-examples

    Preprocessed directory structure (from EgoPriorRenderer):
        my_preprocessed_video/
        ├── exo.mp4           # Exocentric video (784x448, 49 frames)
        ├── ego_Prior.mp4     # Rendered ego prior (448x448, 49 frames)
        └── depth_maps/       # Depth maps from ViPE/MoGE
            ├── 0000.npy
            ├── 0001.npy
            └── ...
    """

    # ==== Direct repo test - test the pipeline with repo's sample videos ====
    if test_repo:
        print("🔄 Checking models...")
        download_models.remote()
        print("✅ Models ready")

        print("\n🧪 Running direct repo test with 'joker' example...")
        print("   GGA disabled (repo examples don't include depth maps)")

        output_bytes = run_repo_example_direct.remote(
            seed=seed,
            use_gga=False,  # Repo examples don't have depth maps
            example_name="joker",  # Just run one example, not all 4
        )

        # Save output
        if not output_path:
            output_path = "./repo_test_output.mp4"

        with open(output_path, "wb") as f:
            f.write(output_bytes)

        print(f"\n✅ Saved: {output_path}")
        print(f"   Size: {len(output_bytes) / 1024 / 1024:.2f} MB")
        return

    # ==== Preprocessed data (from local EgoPriorRenderer) ====
    if preprocessed_dir:
        print("🔄 Checking models...")
        download_models.remote()
        print("✅ Models ready")

        prep_path = Path(preprocessed_dir)
        if not prep_path.exists():
            print(f"❌ Directory not found: {preprocessed_dir}")
            return

        # Check required files
        exo_path = prep_path / "exo.mp4"
        ego_prior_path = prep_path / "ego_Prior.mp4"
        depth_maps_dir = prep_path / "depth_maps"

        print(f"\n📂 Loading preprocessed data from: {prep_path}")

        if not exo_path.exists():
            print(f"❌ Missing: exo.mp4")
            return
        if not ego_prior_path.exists():
            print(f"❌ Missing: ego_Prior.mp4")
            return

        # Read videos
        print(f"   📹 exo.mp4: {exo_path.stat().st_size / 1024 / 1024:.2f} MB")
        with open(exo_path, "rb") as f:
            exo_bytes = f.read()

        print(f"   🎥 ego_Prior.mp4: {ego_prior_path.stat().st_size / 1024 / 1024:.2f} MB")
        with open(ego_prior_path, "rb") as f:
            ego_prior_bytes = f.read()

        # Read depth maps
        depth_maps_bytes = {}
        if depth_maps_dir.exists():
            npy_files = sorted(depth_maps_dir.glob("*.npy"))
            print(f"   🌊 depth_maps/: {len(npy_files)} .npy files")
            for npy_file in npy_files:
                with open(npy_file, "rb") as f:
                    depth_maps_bytes[npy_file.name] = f.read()
        else:
            print(f"   ⚠️  No depth_maps/ directory (GGA will be disabled)")

        video_name = prep_path.name

        print(f"\n🚀 Running inference on '{video_name}'...")
        print(f"   GGA: {not no_gga and len(depth_maps_bytes) > 0}")
        print(f"   Seed: {seed}")

        output_bytes = run_inference_preprocessed.remote(
            exo_video_bytes=exo_bytes,
            ego_prior_bytes=ego_prior_bytes,
            depth_maps_bytes=depth_maps_bytes,
            video_name=video_name,
            seed=seed,
            use_gga=not no_gga,
        )

        # Save output
        if not output_path:
            output_path = f"./{video_name}_ego_output.mp4"

        with open(output_path, "wb") as f:
            f.write(output_bytes)

        print(f"\n✅ Saved: {output_path}")
        print(f"   Size: {len(output_bytes) / 1024 / 1024:.2f} MB")
        return

    print("🔄 Checking models...")
    download_models.remote()
    print("✅ Models ready")

    # ==== Raw video path ====
    if video:
        video_path = Path(video)
        if not video_path.exists():
            print(f"❌ Video not found: {video}")
            return

        video_name = video_path.stem
        print(f"\n📹 Processing raw video: {video_path.name}")
        print(f"   Size: {video_path.stat().st_size / 1024 / 1024:.2f} MB")

        # Read video bytes
        with open(video_path, "rb") as f:
            video_bytes = f.read()

        if preprocess_only:
            # Just preprocess, don't run inference
            print("\n🔧 Running preprocessing only...")
            result = preprocess_video.remote(
                video_bytes=video_bytes,
                video_name=video_name,
                num_frames=num_frames,
            )
            print(f"\n✅ Preprocessing complete!")
            print(f"   Saved to Modal volume: {result['output_dir']}")
            print(f"   ego_Prior.mp4: {result['ego_prior_path']}")
            print(f"\n   To run inference later:")
            print(f"   modal run egox_modal.py --example {video_name}")
            return

        # Full end-to-end processing
        print("\n🚀 Running end-to-end processing (preprocess + inference)...")
        print(f"   Frames: {num_frames}")
        print(f"   GGA: {not no_gga}")
        print(f"   Seed: {seed}")

        output_bytes = process_video_end_to_end.remote(
            video_bytes=video_bytes,
            video_name=video_name,
            num_frames=num_frames,
            seed=seed,
            use_gga=not no_gga,
        )

        # Save output
        if not output_path:
            output_path = str(video_path.parent / f"{video_name}_ego.mp4")

        with open(output_path, "wb") as f:
            f.write(output_bytes)

        print(f"\n✅ Saved: {output_path}")
        print(f"   Size: {len(output_bytes) / 1024 / 1024:.2f} MB")
        return

    # ==== Preprocessed example path ====
    print("🔄 Setting up example data...")
    data_result = setup_example_data.remote()
    examples = data_result.get("examples", [])

    if list_examples:
        print("\n📋 Available Examples:")
        print("=" * 50)
        for ex in examples:
            status = "✅ Ready" if ex["ready"] else "❌ Missing ego_Prior.mp4"
            print(f"  {ex['name']}: {status}")
        print("\n" + "=" * 50)
        print("To run on example:  modal run egox_modal.py --example <name>")
        print("To run on video:    modal run egox_modal.py --video ./video.mp4")
        return

    if not example:
        print("❌ Specify --video <path> or --example <name>")
        print("   Use --list-examples to see available examples")
        return

    # Check example exists and is ready
    ex_info = next((e for e in examples if e["name"] == example), None)
    if not ex_info:
        print(f"❌ Example '{example}' not found. Use --list-examples")
        return
    if not ex_info["ready"]:
        print(f"❌ Example '{example}' missing ego_Prior.mp4 (needs preprocessing)")
        return

    # Run inference on example
    print(f"\n🚀 Running EgoX on '{example}'...")
    print(f"   GGA: {not no_gga}")
    print(f"   Seed: {seed}")

    output_bytes = run_egox_inference.remote(
        example_name=example,
        seed=seed,
        use_gga=not no_gga,
    )

    # Save
    if not output_path:
        output_path = f"./{example}_ego_output.mp4"

    with open(output_path, "wb") as f:
        f.write(output_bytes)

    print(f"\n✅ Saved: {output_path}")
    print(f"   Size: {len(output_bytes) / 1024 / 1024:.2f} MB")