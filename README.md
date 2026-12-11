# Shared-neighbor attention for semantic segmentation

This project extends NACLIP for training-free, open-vocabulary segmentation. The main method, **KK+S**, starts with CLIP's final-layer key–key logits for each attention head. It takes the softmax, removes the CLS row and column, and zeros each patch's self-weight. The cosine similarity between pairs of these attention profiles is added to the original logits before the final softmax. **KK** is the matched key–key control. Both use CLIP ViT-B/16 and disable PAMR.

## Run in Colab

1. Open the notebook and select a GPU runtime. [Open in Colab](https://colab.research.google.com/github/Chowkey/Shared-Neighbor-Attention/blob/main/colab_naclip.ipynb)
2. Run the source and setup cells. The notebook clones `main` by default and sets up an isolated environment at `/content/naclip-env`.
3. Choose **Both (KK vs KK+S)**, **KK only**, **KK+S only**, or **Gaussian ablation**. Start with the default 32-image subset. To reproduce the main results table, select **full** and run the paired comparison on PC59 and ADE20K.

The notebook downloads the pinned validation split automatically. To use a prepared copy, set `PREPARED_DATA_ROOT` to the folder with the paths below.

| Dataset | Images | Paths relative to the data root |
| --- | ---: | --- |
| PASCAL Context-59 (`pc59`) | 5,105 | `JPEGImages/`, `SegmentationClassContext/`, `ImageSets/SegmentationContext/val.txt` |
| ADE20K-150 (`ade20k`) | 2,000 | `images/validation/`, `annotations/validation/` |

Enable `SAVE_TO_DRIVE` to save results under `MyDrive/NACLIP-results`. Otherwise, download results from `/content/NACLIP-results` before disconnecting. If you are working from the submission ZIP, choose `SOURCE_MODE = 'upload'`. For a working tree already synced to `/content/NACLIP`, choose `synced`.

## Run evaluation from a terminal

Run these commands from the repository root. On Colab, the setup cell installs Python 3.10, PyTorch 2.0.1 with CUDA 11.8, MMCV 2.0.1, MMEngine 0.8.4, and MMSegmentation 1.1.1. Use `/content/naclip-env/bin/python` in place of `python` for the evaluation and visualization commands there.

To download the same PC59 split used by the notebook, set `DATA_ROOT` to the destination directory and run:

```bash
python -m pip install huggingface_hub
python tools/download_validation.py --dataset pc59 --data-root "$DATA_ROOT"
```

With the GPU environment ready and `DATA_ROOT` set, run the comparison:

```bash
python tools/run_comparison.py --dataset pc59 --data-root "$DATA_ROOT" \
  --output-dir runs --stage subset --subset-size 32
```

For ADE20K, use `--dataset ade20k` and its own data root. For the report's Gaussian ablation, add `--pair gaussian` to compare fixed Gaussian attention (KK+G) against KK+G+S. Each pair uses the same seed and image IDs. For a single run, use `tools/run_baseline.py`, which defaults to `shared_neighbors_kk`. Pass `--condition none` for KK, `fixed` for KK+G, or `shared_neighbors` for KK+G+S.

Each comparison creates a timestamped directory with `comparison.json`, per-condition summaries, logs, resolved configs, and image IDs. A single-method run writes `summary.json`. Check the per-condition `progress.json` during an evaluation. Subset runs also export masks to `predictions/` and image/ground-truth/prediction panels to `comparisons/`.

## Other evaluation options

Feature-guided and entropy-adaptive Gaussian attention are available as optional single-condition runs. Compare either with `--condition fixed` using the same dataset, subset size, seed, and PAMR setting.

| Condition | Behavior |
| --- | --- |
| `guided` | Gates the Gaussian bias using cosine similarity between penultimate-layer patch features. Supply a cosine threshold and a positive temperature. |
| `entropy` | Scales the Gaussian bias for each query using the normalized entropy of its key–key attention. |

```bash
python tools/run_baseline.py --dataset pc59 --data-root "$DATA_ROOT" \
  --stage subset --condition guided --pamr off --guidance-tau 0.33 \
  --guidance-temperature 0.10 --work-dir runs/pc59-guided

python tools/run_baseline.py --dataset pc59 --data-root "$DATA_ROOT" \
  --stage subset --condition entropy --pamr off --work-dir runs/pc59-entropy
```

These commands use the default subset size of 32 and seed 42. Choose a new work directory for each run.

## Visualize attention and segmentation

```bash
python -m tools.visualization.attention --dataset pc59 --data-root "$DATA_ROOT" \
  --images '2008_001745:person' --output-dir runs/pc59-visualization
```

This renders paired attention maps and segmentation overlays for the specified images. Use comma-separated `image_id:class` pairs for multiple images. Add `--pair gaussian` to visualize the Gaussian ablation. For ADE20K, use IDs and class names from its validation split and [class list](configs/cls_ade20k.txt).

## Source layout

| Path | Purpose |
| --- | --- |
| [clip/model.py](clip/model.py), [clip/spatial_bias.py](clip/spatial_bias.py) | Final-layer attention and the shared-neighbor similarity bonus |
| [naclip.py](naclip.py), [configs/](configs/) | Segmentation model, text prompts, sliding-window inference, and dataset configs |
| [tools/run_comparison.py](tools/run_comparison.py), [tools/run_baseline.py](tools/run_baseline.py) | Paired evaluation and single-condition evaluation |
| [tools/visualization/](tools/visualization/) | Attention plots, segmentation overlays, and subset prediction exports |
| [tools/download_validation.py](tools/download_validation.py) | Download the pinned validation splits used by the notebook |

## Sync local edits to Colab

For local development on Ubuntu, run `bash tools/setup_ubuntu.sh` to install the Colab CLI. Use `python3 tools/colab_cli.py sessions` to find an idle session. For the `naclip` session, run:

```bash
python3 tools/colab_cli.py sync --session naclip
python3 tools/colab_cli.py setup --session naclip
python3 tools/colab_cli.py smoke --session naclip
```

Use `python3 tools/colab_cli.py new --session naclip` to request a T4 if you need a new session. In VS Code, select a Colab GPU kernel for the notebook to execute its cells remotely.

## Reported results

The report's main full-validation comparison used seed 42, reduced CLIP ViT-B/16, and PAMR disabled. Changes are in percentage points.

| Validation split | Images | KK mIoU (%) | KK+S mIoU (%) | mIoU change | Boundary accuracy change | Interior accuracy change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PASCAL Context-59 | 5,105 | 35.29 | 35.56 | +0.27 | +0.2478 | +0.2697 |
| ADE20K-150 | 2,000 | 17.40 | 17.60 | +0.20 | +0.2744 | +0.3633 |

Boundary accuracy pools valid pixels within three pixels of a class boundary. Interior accuracy pools the remaining valid pixels.

## Upstream attribution

The segmentation baseline is based on [NACLIP](https://arxiv.org/abs/2404.08181) by Sina Hajimiri, Ismail Ben Ayed, and Jose Dolz (WACV 2025). Its implementation draws on [OpenAI CLIP](https://github.com/openai/CLIP), [SCLIP](https://github.com/wangf3014/SCLIP), and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). See [LICENSE](LICENSE).
