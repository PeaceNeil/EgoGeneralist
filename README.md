<div align="center">

# EgoGeneralist

**Unifying Egocentric Action–Video Tasks through Video-Native Modeling**

<p align="center"><a href="https://www.neiljin.site/egogeneralist_page/"><img src="assets/badges/project.svg" alt="Project website" width="87" height="30"></a>&nbsp; <a href="https://arxiv.org/abs/2611.08477"><img src="assets/badges/arxiv.svg" alt="arXiv: 2611.08477" width="76" height="30"></a>&nbsp; <a href="https://huggingface.co/NeilJin/EgoGeneralist"><img src="assets/badges/weights.svg" alt="Hugging Face model weights" width="126" height="30"></a>&nbsp; <a href="https://www.modelscope.cn/models/PeaceNeil/EgoGeneralist"><img src="assets/badges/modelscope.svg" alt="ModelScope model weights" width="119" height="30"></a></p>

<p><a href="#quick-start">Quick Start</a>&emsp;<a href="#inference">Inference</a>&emsp;<a href="#training">Training</a>&emsp;<a href="#citation">Citation and License</a></p>

</div>

<p align="center">
  <a href="https://www.neiljin.site/egogeneralist_page/"><img src="assets/teaser.gif" alt="EgoGeneralist: animated demonstrations of six egocentric action–video tasks"></a>
</p>

**EgoGeneralist** is a unified framework for egocentric action–video modeling that bridges pretrained video generators and metric 3D human motion. It supports:

- **Action-conditioned video generation** — Generate egocentric videos from 3D actions and text.
- **Egocentric 3D pose estimation** — Recover 3D body poses, hand poses, and camera motion from video.
- **Joint action–video generation** — Generate synchronized 3D actions and videos from text.

Each task can be performed with or without an initial target state.

<a name="quick-start"></a>

## 🚀 Quick Start

### Environment

From the repository root on Linux with CUDA GPUs:

```bash
conda create -n egogeneralist python=3.10 -y
conda activate egogeneralist
# CUDA 12.1 example; use a matching PyTorch/torchvision build for your driver.
python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

### Weights

Download the adapters and shared decoder, then choose the Wan2.2 backbone for
your task. The quick start uses T2V.

```bash
hf download NeilJin/EgoGeneralist --local-dir models/egogeneralist

# Wan2.2 — Hugging Face
hf download Wan-AI/Wan2.2-I2V-A14B --local-dir models/Wan-AI/Wan2.2-I2V-A14B
hf download Wan-AI/Wan2.2-T2V-A14B --local-dir models/Wan-AI/Wan2.2-T2V-A14B

# ModelScope alternative
# python -m pip install modelscope
# modelscope download --model PeaceNeil/EgoGeneralist --local_dir models/egogeneralist
# modelscope download --model Wan-AI/Wan2.2-I2V-A14B --local_dir models/Wan-AI/Wan2.2-I2V-A14B
# modelscope download --model Wan-AI/Wan2.2-T2V-A14B --local_dir models/Wan-AI/Wan2.2-T2V-A14B
```

Keep `checkpoint_metadata.json` beside the EgoGeneralist checkpoint.

### First run: text-only generation

After preparing the T2V weights and decoder, try **text-only joint action–video
generation**. No EgoDex data or input media is needed:

```bash
python scripts/infer.py --base-model t2v --task wam \
  --checkpoint models/egogeneralist/t2v/diffusion_pytorch_model.safetensors \
  --prompt "First-person view outdoors on a snowy hillside at midday. Blue parka sleeves and red mittens frame hands packing loose snow into a snowball, pine trees beyond." \
  --devices 0,1,2,3 --seed 42 --output-dir outputs/quick_start
```

Set `--devices` to the GPU IDs you want to use.

**Inference output:** Generated video with synchronized 3D hand poses overlaid.

<p align="center">
  <img src="assets/quick_start_overlay.gif" width="480" style="max-width: 100%; height: auto;" alt="Generated hand poses overlaid on the video of red mittens packing a snowball">
</p>

<a name="inference"></a>

## 🎬 Inference

### Prepare the inference demo

The examples use frames 0–40 of `test/basic_pick_place/27` from EgoDex.
The right hand picks up a brown egg from a wooden table and places it in a yellow bowl.
Skip this step for text-only generation. Run the commands from the repository
root; if you already have the
EgoDex test archive (16 GB), put it at `data/test.zip` and skip the download.

```bash
curl -fL https://ml-site.cdn-apple.com/datasets/egodex/test.zip -o data/test.zip
unzip data/test.zip 'test/basic_pick_place/27.mp4' 'test/basic_pick_place/27.hdf5' -d data/egodex_demo
python scripts/prepare_demo.py
```

This creates two 41-frame videos, their first-frame images, and `action.npz`
under `data/demo/`. No GPU or model weights are needed for this step.

### Inference modes

Choose the backbone that matches your checkpoint. Each cell lists the required inputs.

| `TASK` | `BASE_MODEL=t2v` (no initial target state) | `BASE_MODEL=i2v` (with initial target state) |
|---|---|---|
| Action-conditioned egocentric video generation (`wm`) | `--prompt` + `--action-input` (ego-view video) | `--prompt` + `--action-input` (ego-view video) + `--rgb-input` (first frame) |
| Egocentric 3D pose estimation (`idm`) | `--rgb-input` (video) | `--rgb-input` (video) + `--action-input` (first PoseGrid frame) |
| Joint action–video generation (`wam`) | **Text-only generation:** `--prompt` | **World-action policy:** `--prompt` + `--rgb-input` (first frame) + `--action-input` (first PoseGrid frame) |

### Run inference

This text-only example shows two hands pulling apart a loaf of bread beside
a sunflower field. For other modes, change
`BASE_MODEL`, `TASK`, and the input flags as shown above. Set `--devices` to your GPU IDs.

```bash
BASE_MODEL=t2v
TASK=wam

python scripts/infer.py \
  --base-model "$BASE_MODEL" --task "$TASK" \
  --checkpoint "models/egogeneralist/${BASE_MODEL}/diffusion_pytorch_model.safetensors" \
  --devices 0,1,2,3,4,5,6,7 --seed 1720468658 --output-dir "outputs/${BASE_MODEL}_${TASK}" \
  --prompt "First-person view at a low picnic table beside a sunflower field in the morning, wearing cream linen sleeves; warm sunlight falls across a wooden board and a red thermos. Both hands hold a freshly baked loaf above the wooden board and slowly pull it into two pieces, revealing the soft interior and a little escaping steam. Each hand keeps holding one piece above the board after the loaf separates."
```

<details>
<summary><strong>More inference examples</strong></summary>

Run these from the repository root after preparing the weights and demo clip.

**Action-conditioned I2V generation**

Both WM examples also save `wm_rgb_gt_hand_overlay.mp4`. Omit `--overlay-action`
to skip the overlay without changing the generated video.

```bash
python scripts/infer.py --base-model i2v --task wm \
  --checkpoint models/egogeneralist/i2v/diffusion_pytorch_model.safetensors \
  --rgb-input data/demo/first_frame.png --action-input data/demo/ego_action.mp4 \
  --overlay-action data/demo/action.npz \
  --prompt "Pick up the brown egg from the wood table with the right hand and place it into the yellow bowl." \
  --devices 0,1,2,3,4,5,6,7 --seed 42 --output-dir outputs/i2v_wm
```

**Action-conditioned T2V generation**

```bash
python scripts/infer.py --base-model t2v --task wm \
  --checkpoint models/egogeneralist/t2v/diffusion_pytorch_model.safetensors \
  --action-input data/demo/ego_action.mp4 \
  --overlay-action data/demo/action.npz \
  --prompt "The right hand picks up a white bird's egg from a dark wooden table and gently places it in a nest of dry twigs on the same table. The table stands in a lush tropical jungle, surrounded by green ferns and broad leaves, with soft sunlight filtering through the dense canopy." \
  --devices 0,1,2,3,4,5,6,7 --seed 42 --output-dir outputs/t2v_wm
```

Both IDM examples save `idm_rgb_decoded_hand_overlay.mp4` in the output directory.
The overlay projects the predicted hands onto the input video using the predicted
camera motion and EgoDex intrinsics.

**Egocentric 3D pose estimation — with an initial action state (I2V)**

```bash
python scripts/infer.py --base-model i2v --task idm \
  --checkpoint models/egogeneralist/i2v/diffusion_pytorch_model.safetensors \
  --rgb-input data/demo/rgb_41frames.mp4 --action-input data/demo/posegrid_first_frame.png \
  --devices 0,1,2,3,4,5,6,7 --seed 42 --output-dir outputs/i2v_idm
```

**Egocentric 3D pose estimation — without an initial action state (T2V)**

```bash
python scripts/infer.py --base-model t2v --task idm \
  --checkpoint models/egogeneralist/t2v/diffusion_pytorch_model.safetensors \
  --rgb-input data/demo/rgb_41frames.mp4 \
  --devices 0,1,2,3,4,5,6,7 --seed 42 --output-dir outputs/t2v_idm
```

**World-action policy**

```bash
python scripts/infer.py --base-model i2v --task wam \
  --checkpoint models/egogeneralist/i2v/diffusion_pytorch_model.safetensors \
  --rgb-input data/demo/first_frame.png --action-input data/demo/posegrid_first_frame.png \
  --prompt "Reach for the yellow bowl with the right hand and grasp it." \
  --devices 0,1,2,3,4,5,6,7 --seed 42 --output-dir outputs/i2v_wam
```

</details>

<details>
<summary><strong>Inference arguments</strong></summary>

| Argument | Description | Requirement or default |
|---|---|---|
| `--base-model` | Backbone: `i2v` or `t2v`. | Required |
| `--task` | Task: `wm`, `idm`, or `wam`. | Required |
| `--checkpoint` | Path to the EgoGeneralist `.safetensors` file. Keep `checkpoint_metadata.json` alongside it. | Required |
| `--devices` | GPU IDs, e.g. `0,1,2,3`. The GPU count must divide 40. | Required |
| `--output-dir` | Directory for this run’s results. | Required |
| `--prompt` | Text instruction in quotes. Omit for IDM. | Required for WM and WAM |
| `--rgb-input` | First-frame image (`.png`, `.jpg`) or 41-frame RGB video (`.mp4`) for IDM. | [See modes](#inference-modes) |
| `--action-input` | 41-frame ego-view action video (`.mp4`) for WM or first-frame PoseGrid image (`.png`) for I2V IDM/WAM. | [See modes](#inference-modes) |
| `--overlay-action` | Matching `action.npz` from `prepare_demo.py` for hand visualization. | Optional for WM only |
| `--seed` | Random seed. | `1` |
| `--num-inference-steps` | Number of denoising steps. | `40` |
| `--cfg-scale` | Text guidance for WM and WAM. Pass one value or two (low noise first). | I2V: `3.5 3.5`<br>T2V: `3 4` |

For additional options, run `python scripts/infer.py --help`.

</details>

<a name="training"></a>

## ⚙️ Training

### Prepare EgoDex data

Keep the original EgoDex directory structure. Each episode pairs an RGB video
and an annotation file with the same stem:

```text
data/egodex/
├── train/
│   └── <part>/<task>/
│       ├── <episode>.mp4
│       └── <episode>.hdf5
└── val/  # same layout, separate episodes
```

Keep train and validation episodes disjoint. To use different roots, set
`dataset.params.root` and `val_dataset.params.root` in the training YAML.
Action renders are built from the annotations during training; no separate
rendered dataset is required.

### Launch training

```bash
python -m pip install -r requirements-training.txt
accelerate launch --config_file configs/accelerate_config.yaml \
  --num_processes 8 scripts/train.py \
  --config configs/egogeneralist_wan22_i2v_train.yaml
```

Set `--num_processes` to the number of GPUs. I2V and T2V training previews
adapt automatically to the available training processes.

For T2V, use `configs/egogeneralist_wan22_t2v_train.yaml`; for decoder
training, use `configs/skeleton_latent_action_decoder_train.yaml`.

## 🙏 Acknowledgements

We thank the authors of [Wan2.2](https://github.com/Wan-Video/Wan2.2),
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), and
[UniVidX](https://github.com/houyuanchen111/UniVidX) for the code used in this project.

<a name="citation"></a>

## 📖 Citation and License

If you find EgoGeneralist helpful, please cite the paper:

```bibtex
@article{jin2026egogeneralist,
  title   = {EgoGeneralist: Unifying Egocentric Action-Video Tasks through Video-Native Modeling},
  author  = {Jin, Yanlin and Yang, Bowen and Zhang, Cheng and Yang, Yifan and Li, Zhe and Cai, Jianfei and Zhu, Kai},
  journal = {arXiv preprint arXiv:2611.08477},
  year    = {2026}
}
```

The code is released under the [EgoGeneralist License v1.0](LICENSE).
