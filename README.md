# FoundationPose — 6-DoF Object Pose Estimation & Tracking

Implementation of [FoundationPose (CVPR 2024 Highlight)](https://arxiv.org/abs/2312.08344) — a foundation model for 6-DoF object pose estimation and tracking that works **zero-shot on novel objects** without any retraining.

## Demo

https://github.com/Emptypea/FoundationPose-6DoF-Pose-Estimation/assets/mustard_demo.mp4

## What this project demonstrates

- 6-DoF pose estimation and tracking of the YCB mustard bottle through a full robot manipulation sequence
- Zero-shot generalization — no per-object fine-tuning required, only a CAD model at test time
- Running on **RTX 3050 Ti (4GB VRAM)** with custom memory optimizations 
- Full Sim2Real pipeline: simulation testing → real-world deployment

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

| Object | Frames | GPU | VRAM Used |
|--------|--------|-----|-----------|
| YCB Mustard Bottle | 737 | RTX 3050 Ti | ~3.8GB |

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
- [ ] Novel object demo (water bottle — zero-shot)
- [ ] Grasp planning integration with MuJoCo
- [ ] ROS 2 integration — publish pose as PoseStamped topic

## Hardware
- CPU: Intel Core i7 (16 cores)
- GPU: NVIDIA RTX 3050 Ti Laptop (4GB VRAM)
- RAM: 16GB
- OS: Ubuntu 22.04
EOF