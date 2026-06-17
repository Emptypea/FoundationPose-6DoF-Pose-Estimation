# FoundationPose — 6-DoF Object Pose Estimation & Tracking

Implementation of [FoundationPose (CVPR 2024 Highlight)](https://arxiv.org/abs/2312.08344) — a foundation model for 6-DoF object pose estimation and tracking that works **zero-shot on novel objects** without any retraining.

## Demos

### YCB Mustard Bottle — Benchmark Sequence (737 frames)
https://github.com/user-attachments/assets/a33fd28a-6268-4f34-b44f-0ba5e1ce5487

### Screwdriver — Novel Object, Zero-Shot (200 frames)
> Object not seen during training. No fine-tuning. CAD model only.

*(see Releases → screwdriver_demo.mp4)*

## What this project demonstrates

- 6-DoF pose estimation and tracking of the YCB mustard bottle through a full robot manipulation sequence
- Zero-shot generalization — no per-object fine-tuning required, only a CAD model at test time
- Running on **RTX 3050 Ti (4GB VRAM)** with custom memory optimizations 
- Full Sim2Real pipeline: simulation testing → real-world deployment

## Novel Object Pipeline (screwdriver)

For novel objects not in any training dataset, a full synthetic data pipeline was built using MuJoCo:

1. **Mesh download + scaling** — sourced from HuggingFace, scaled to real-world size (18cm), centered at origin
2. **Scene rendering** — MuJoCo EGL headless rendering of 200 frames with object rotating 360°
3. **Segmentation-based masking** — uses MuJoCo's segmentation renderer for a pixel-perfect object mask, no depth threshold tuning needed
4. **Depth rendering** — saved as uint16 PNG in millimetres, matching FoundationPose's expected format

> Key insight: depth thresholding breaks every time the camera moves. Segmentation rendering is camera-independent and requires zero re-tuning.

## Novel Object Pipeline (screwdriver)

For novel objects not in any training dataset, a full synthetic data pipeline was built using MuJoCo:

1. **Mesh download + scaling** — sourced from HuggingFace, scaled to real-world size (18cm), centered at origin
2. **Scene rendering** — MuJoCo EGL headless rendering of 200 frames with object rotating 360°
3. **Segmentation-based masking** — uses MuJoCo's segmentation renderer for a pixel-perfect object mask, no depth threshold tuning needed
4. **Depth rendering** — saved as uint16 PNG in millimetres, matching FoundationPose's expected format

> Key insight: depth thresholding breaks every time the camera moves. Segmentation rendering is camera-independent and requires zero re-tuning.

## Key modifications for 4GB VRAM

The official implementation requires 8GB+ VRAM. These changes make it run on 4GB:

1. **Reduced rotation candidates** — `min_n_views=20, inplane_step=90` (from 40/60), reducing candidates from 252 → 168
2. **Reduced refiner iterations** — `--est_refine_iter 2 --track_refine_iter 1`
3. **PyTorch memory config** — `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,garbage_collection_threshold:0.6`

## Setup

### Requirements
- Ubuntu 20.04 / 22.04
- NVIDIA GPU (4GB+ VRAM)
- Docker with nvidia-container-toolkit
- CUDA 11.8+

### Installation

```bash
# Clone FoundationPose
git clone https://github.com/NVlabs/FoundationPose.git
cd FoundationPose

# Pull Docker image
docker pull wenbowen123/foundationpose

# Download weights (Google Drive)
# https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i
mkdir -p weights/
# Place 2023-10-28-18-33-37/ and 2024-01-11-20-02-45/ in weights/

# Apply 4GB VRAM fixes
sed -i 's/self.make_rotation_grid(min_n_views=40, inplane_step=60)/self.make_rotation_grid(min_n_views=20, inplane_step=90)/' estimater.py
sed -i 's/def make_rotation_grid(self, min_n_views=40, inplane_step=60)/def make_rotation_grid(self, min_n_views=20, inplane_step=90)/' estimater.py

# Build inside Docker
docker run --gpus all \
  -v $(pwd):/FoundationPose \
  -w /FoundationPose \
  --network host \
  -it wenbowen123/foundationpose bash

MAX_JOBS=2 bash build_all.sh
python check_env.py
```

### Run demo

```bash
docker run --gpus all \
  -v $(pwd):/FoundationPose \
  -w /FoundationPose \
  --network host \
  -e PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,garbage_collection_threshold:0.6 \
  -it wenbowen123/foundationpose bash

python run_demo.py \
  --mesh_file demo_data/mustard0/mesh/textured_simple.obj \
  --test_scene_dir demo_data/mustard0 \
  --debug_dir debug_vis_mustard \
  --est_refine_iter 2 \
  --track_refine_iter 1 \
  --debug 2
```

## Results

| Object | Frames | GPU | VRAM Used | Mode |
|--------|--------|-----|-----------|------|
| YCB Mustard Bottle | 737 | RTX 3050 Ti | ~3.8GB | Model-based |
| Screwdriver | 200 | RTX 3050 Ti | ~3.8GB | Zero-shot novel |

## Paper

```bibtex
@inproceedings{foundationpose2024,
  title={FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects},
  author={Wen, Bowen and Yang, Wei and Kautz, Jan and Birchfield, Stan},
  booktitle={CVPR},
  year={2024}
}
```

## Next Steps
- [ ] Real-time webcam demo with Depth-Anything V2 monocular depth
- [x] Novel object demo (screwdriver — zero-shot)
- [ ] Grasp planning integration with MuJoCo
- [ ] ROS 2 integration — publish pose as PoseStamped topic

## Hardware
- CPU: Intel Core i7 (16 cores)
- GPU: NVIDIA RTX 3050 Ti Laptop (4GB VRAM)
- RAM: 16GB
- OS: Ubuntu 22.04
EOF