---
title: Industrial Surface Defect Detection System
emoji: 🏭
colorFrom: slate
colorTo: cyan
sdk: gradio
sdk_version: 5.23.3
app_file: app.py
python_version: 3.10.13
pinned: false
---

# Industrial Surface Defect Detection System

AI-powered industrial surface inspection using Model3, the project's trained FPN with EfficientNet-B3 encoder. This Space downloads its model checkpoint and configuration from a separate Hugging Face Model Repository at startup.

## What this app reproduces

The inference path follows `project_notebooks/Final_notebook.ipynb`:

1. Decode to grayscale at the original 128 × 800 resolution; images are not resized.
2. Convert uint8 pixels to float32 in `[0, 1]`, then standardize each image as `(x - mean) / max(std, 0.05)`.
3. Run Model3 three times: original, horizontal flip, and vertical flip. Flip the latter outputs back and average the five-class softmax probabilities for the four defect classes.
4. Apply the per-class probability threshold, optional argmax gate, 8-connected component filter, and minimum total area from the Model3 post-processing settings.

The checkpoint is loaded with `weights_only=True` and a strict state-dictionary match. It is never retrained or modified. The post-processing values currently bundled in `postprocessing.json` are the Model3 values supplied for this deployment. The app labels probabilities as thresholds, not calibrated confidence scores.

| Class | Threshold | Argmax gate | Minimum component | Minimum total |
|---|---:|:---:|---:|---:|
| defect_a | 0.20 | No | 50 | 0 |
| defect_b | 0.10 | No | 100 | 0 |
| defect_c | 0.20 | No | 25 | 0 |
| defect_d | 0.20 | No | 100 | 250 |

Masks, overlay, and JSON summary are provided in the UI for download. Pixel counts and area percentages are calculated from the final post-processed binary masks.

## Repository contents and local run

The deployment modules are in `deployment/`; root `app.py` is the Gradio entry point. The root `models/` folder is Git-ignored and is only a local development fallback.

Install the deployment dependencies in a Python environment with a PyTorch-compatible CPU or CUDA build:

```powershell
python -m pip install -r deployment/requirements.txt
$env:HF_MODEL_REPO = "your-hf-username/industrial-defect-model3"
python app.py
```

For private repositories, also set `$env:HF_TOKEN` to a read-scoped Hugging Face token. Never commit the token or a `.env` file. In this checkout, the provided local weights are under `models/`; when `HF_MODEL_REPO` is unset, local inference uses `models/best.pt` and `models/config.json`.

The upload endpoint accepts PNG/JPG/JPEG images up to 15 MB at the original 128 × 800 size. Other image sizes are rejected rather than resized because the notebook does not resize images.

### Local test procedure

Run the focused preprocessing, mask, and visualization tests:

```powershell
python -m unittest discover -s deployment/tests -v
```

Run `python app.py` with `HF_MODEL_REPO` set (or with the local `models/` files present) to verify checkpoint download/load, architecture reconstruction, Gradio startup, and inference on an image. Check app logs for the selected device and model load. The Gradio interface exposes output shapes through the rendered result dimensions and includes direct downloads for all generated outputs.

The supplied development environment currently blocks loading `torch_python.dll` under its Windows Application Control policy. Therefore, a successful checkpoint-load or end-to-end inference run cannot be claimed from that environment until the policy/runtime issue is resolved.

## Hugging Face setup

### A. Create an account and token

1. Create/sign in to an account at [huggingface.co](https://huggingface.co/).
2. In **Settings → Access Tokens**, create a fine-grained token with read access to the private model repository. A public model can be downloaded without a token.
3. Keep the token private. Add it as a Space Secret named `HF_TOKEN`; do not put it in this README, source code, or a committed `.env`.

### B. Upload the Model3 files

1. Create a **Model** repository named `industrial-defect-model3`.
2. Upload the existing `best.pt` and `config.json` from the local `models/` folder. Do not retrain or resave the checkpoint.
3. Confirm both filenames appear at the repository root. Set visibility to public for unauthenticated downloads or private to require the Space's read token.
4. Optional CLI upload:

   ```powershell
   python -m pip install -U huggingface_hub
   hf auth login
   hf upload your-hf-username/industrial-defect-model3 models/best.pt best.pt --repo-type model
   hf upload your-hf-username/industrial-defect-model3 models/config.json config.json --repo-type model
   ```

   Alternatively, use `HfApi().upload_file(path_or_fileobj="models/best.pt", path_in_repo="best.pt", repo_id="your-hf-username/industrial-defect-model3", repo_type="model")` and repeat for `config.json`. Authenticate with `HF_TOKEN` or `hf auth login`; never embed tokens in scripts.

### C. Create the Gradio Space

1. Create a new Space, for example `industrial-defect-detection-demo`, and select **Gradio**.
2. Keep the deployment source layout: root `app.py`, root `README.md`, and the `deployment/` package. Spaces reads dependency lists from the repository-root `requirements.txt`; copy `deployment/requirements.txt` to the Space repository root as `requirements.txt`. Keep the original project-level `requirements.txt` unchanged in this source repository.
3. Upload/push `app.py`, the complete `deployment/` directory, the Space `README.md` (this file, with its YAML metadata), and the copied deployment `requirements.txt`. Do not upload `.env` or local model weights to the application Space.
4. Under **Settings → Variables and secrets**, add `HF_MODEL_REPO=your-hf-username/industrial-defect-model3`. Add `HF_TOKEN` as a Secret only if the model repository is private. Optional filename overrides are `HF_MODEL_FILENAME=best.pt` and `HF_CONFIG_FILENAME=config.json`.
5. Select CPU hardware for a smaller, slower demo or a GPU Space for faster inference. The same checkpoint and preprocessing are used on either device.
6. Watch the Space **Build logs** for dependency installation and **Runtime logs** for model-download/loading errors.

### D. Model download behavior

On startup, `deployment/model_loader.py` reads `HF_MODEL_REPO`, and calls `hf_hub_download` separately for the checkpoint and config with `repo_type="model"`. If `HF_TOKEN` is configured, it is passed only to the backend Hub client. The app validates the config, reconstructs `smp.FPN(encoder_name="efficientnet-b3", encoder_weights=None, in_channels=1, classes=5, activation=None)`, loads the state dictionary strictly, then caches the evaluation-mode model for the process lifetime.

### E. Verify deployment

1. Open the Space URL after its status is **Running**.
2. Upload a 128 × 800 PNG/JPG/JPEG image and select **Run inspection**.
3. Review the original, overlay, combined mask, four class masks, per-class pixel/area summary, status, and inference duration.
4. Download the combined mask, overlay, class masks, and JSON summary from the results section.
5. Try a second image and confirm the Space remains responsive. A missing/private model, invalid file, or GPU out-of-memory condition is reported without exposing secrets or internal stack traces.

## Troubleshooting

- **Missing model files:** verify both `best.pt` and `config.json` exist in the Model Repository and that the configured filenames match.
- **403/repository not found:** check `HF_MODEL_REPO`, repository visibility, and that `HF_TOKEN` is a Space Secret with read access.
- **Config mismatch:** upload the Model3 `config.json`; the app intentionally rejects other architectures, encoders, image dimensions, or class-head sizes.
- **Invalid checkpoint/state-dict mismatch:** ensure `best.pt` is the Model3 checkpoint from `final_m3_fpn_effb3_softmax5`, not a W&B wrapper checkpoint or another model's weights.
- **Input rejected:** provide a valid PNG/JPG/JPEG at exactly 800 × 128 pixels and below 15 MB.
- **Torch dependency/startup failure:** for ZeroGPU, use a supported Python runtime (3.10.13 or 3.12.12) and PyTorch 2.8 or newer; check the Space build log.
- **GPU out of memory:** switch the Space to suitable GPU hardware or CPU. Inputs are intentionally restricted to the trained resolution; inference is not retried with altered settings.

## Provenance and limitations

- Model architecture and input preprocessing: `project_notebooks/4_model3_fpn_efficientnet_b3.ipynb`.
- Final TTA, thresholding, and connected-component behavior: `project_notebooks/Final_notebook.ipynb`.
- The app does not load the Kaggle dataset, retrain, resize, or tune post-processing at runtime.
- The original notebook's validation images are not bundled as public test fixtures, so this repository does not claim numerical parity against the notebook's validation predictions.
