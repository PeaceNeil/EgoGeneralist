# EgoGeneralist weights

```bash
hf download NeilJin/EgoGeneralist --local-dir models/egogeneralist
```

```text
models/
  egogeneralist/
    i2v/
      diffusion_pytorch_model.safetensors
      checkpoint_metadata.json
    t2v/
      diffusion_pytorch_model.safetensors
      checkpoint_metadata.json
    posegrid_decoder.safetensors
  Wan-AI/
    Wan2.2-I2V-A14B/
    Wan2.2-T2V-A14B/
```

Download the matching Wan2.2 backbone separately. Keep both diffusion experts,
the text encoder, tokenizer and VAE in the original repository layout.
Each adapter needs its own metadata file. Both share the PoseGrid decoder.
