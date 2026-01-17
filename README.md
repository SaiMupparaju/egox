# EgoX Modal Deployment

Serverless deployment of [EgoX](https://github.com/DAVIAN-Robotics/EgoX) - Egocentric Video Generation from Exocentric Video.

EgoX generates first-person POV video from third-person video input using video diffusion models.

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install modal
modal setup  # First-time authentication
```

### 2. Deploy the App

```bash
modal deploy egox_modal.py
```

### 3. Download Models (First Run)

```bash
modal run egox_modal.py --download-only
```

This downloads:
- **Wan2.1-I2V-14B** (~25GB) - Base video diffusion model
- **EgoX LoRA weights** - Fine-tuned weights for exo-to-ego transformation

### 4. Process a Video

```bash
# Single video
modal run egox_modal.py --video-path ./videos/my_video.mp4

# With custom output path
modal run egox_modal.py --video-path ./videos/my_video.mp4 --output-path ./output.mp4

# With custom prompt and seed
modal run egox_modal.py --video-path ./videos/my_video.mp4 --prompt "A person cooking" --seed 123
```

## 📁 Directory Structure

```
egox_modal/
├── egox_modal.py      # Main Modal app
├── test_egox.py       # Test script for batch processing
├── requirements.txt   # Python dependencies
├── README.md          # This file
└── videos/            # Put your input videos here
    ├── video1.mp4
    ├── video2.mp4
    └── ...
```

## 🧪 Test Script

The test script provides convenient batch processing:

```bash
# List videos in ./videos/
python test_egox.py --list

# Process a single video
python test_egox.py --video ./videos/my_video.mp4

# Process all videos in ./videos/
python test_egox.py --all

# Custom output directory
python test_egox.py --all --output-dir ./ego_outputs/

# Use REST API endpoint (after deployment)
python test_egox.py --video ./videos/my_video.mp4 --api-url https://your-endpoint.modal.run
```

## 🌐 REST API

After deployment, you can also use the REST API endpoint:

```bash
# Get your endpoint URL after deployment
modal deploy egox_modal.py
```

### API Request

```python
import base64
import requests

# Read and encode video
with open("input.mp4", "rb") as f:
    video_b64 = base64.b64encode(f.read()).decode()

# Send request
response = requests.post(
    "https://your-endpoint.modal.run/api_generate",
    json={
        "video_base64": video_b64,
        "prompt": "A person in a kitchen",  # optional
        "seed": 42  # optional
    }
)

# Save output
result = response.json()
output_bytes = base64.b64decode(result["video_base64"])
with open("output_ego.mp4", "wb") as f:
    f.write(output_bytes)
```

## ⚙️ Configuration

### GPU Selection

The default uses A100-80GB. You can modify in `egox_modal.py`:

```python
# Options:
gpu=modal.gpu.A100(size="80GB")  # Default, best quality
gpu=modal.gpu.A100(size="40GB")  # Cheaper, may need optimization
gpu=modal.gpu.H100()              # Faster, more expensive
```

### Container Settings

```python
timeout=1800,              # Max 30 min per request
container_idle_timeout=300,  # Keep warm for 5 min
```

## 📊 Resource Requirements

| Resource | Requirement |
|----------|-------------|
| GPU VRAM | <80GB |
| Storage | ~50GB (models) |
| Generation Time | ~2-5 min per video |

## ⚠️ Limitations

1. **Fixed Camera Input**: EgoX works best with fixed-camera third-person video
2. **49 Frame Limit**: Maximum output is 49 frames (~2 seconds at 24fps)
3. **Resolution**: Optimized for 448×784 (exo) → 448×448 (ego)
4. **Generation vs Reconstruction**: EgoX uses diffusion to generate plausible content for unseen areas - it's not pure reconstruction

## 🔧 Troubleshooting

### Models not downloading
```bash
# Check HuggingFace authentication
huggingface-cli login

# Or set token in Modal secrets
modal secret create huggingface-secret HF_TOKEN=<your_token>
```

### Out of memory
- Reduce `num_inference_steps` (default 50)
- Use smaller batch of frames
- Switch to A100-80GB if using smaller GPU

### Slow cold starts
- Keep containers warm with `container_idle_timeout`
- Use `@modal.enter()` for model loading

## 📚 References

- [EgoX Paper](https://arxiv.org/abs/2512.08269)
- [EgoX GitHub](https://github.com/DAVIAN-Robotics/EgoX)
- [EgoX Project Page](https://keh0t0.github.io/EgoX/)
- [Modal Documentation](https://modal.com/docs)

## 📄 License

EgoX model weights and code are subject to their original licenses. This deployment wrapper is provided as-is.