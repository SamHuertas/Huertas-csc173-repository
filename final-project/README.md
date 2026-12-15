# Car Damage Detection and Severity Grading with YOLOv8 Segmentation
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Sam Alexis G. Huertas, 2023-0282  
**Semester:**  AY 2026-2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org)

## Abstract
Judging how badly a car is damaged from a photo is slow when it is done by hand, and the answer depends on who looks.
This project builds a screening tool that takes one photo of a car and returns a grade (none, minor, moderate or
severe) together with the reasons for it. Two YOLOv8 instance-segmentation models are fine-tuned on the public
*car-parts-and-damage* dataset (1,812 photos): one finds eight damage types (dent, scratch, paint chip, cracked,
broken part, missing part, flaking, corrosion) and the other finds 21 car parts. Each damage outline is matched to
the part it overlaps most, which gives the share of that part that is damaged and the share of the visible car that is
damaged. A set of transparent rules over these numbers produces the grade and lists which rule decided it. The photos
were split 70/15/15 with near-duplicate photos kept together, so the test photos are never copies of training
photos. On the test split the parts model reaches 0.854 mask mAP50 and the damage model 0.128, which is weak: small
damage such as scratches and paint chips is mostly missed, while large damage (missing and broken parts, dents) is
found more often. The grades on the 122 test photos are 13 none, 17 minor, 33 moderate and 59 severe. The system is
delivered as a command-line tool and a Gradio web app whose hover viewer highlights each damage and its part. It is
a screening demo and not a repair-cost estimate or insurance decision.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
After a collision, someone has to look at the car and decide how serious the damage is: is a quick repair enough, or
does the car need a full assessment? That first look is subjective and slow, and it is often needed for many cars at
once (insurance claims, rental returns, workshops). A tool that gives a consistent first grade from a photo, and says
why, can help sort cars into "quick look" and "needs a proper check". Locally, the same idea can support small
repair shops and rental businesses that do not have an assessor for every car.

### Objectives
- Detect damage and car parts as pixel outlines (instance segmentation), not just boxes, so that the share of a
  panel that is damaged can be measured.
- Grade each photo with rules that are written down in one place and that explain every grade.
- Deliver a working web app and command-line tool, with tests that run without a GPU.
- Be honest about the limits: report the weak damage model, what was tried to improve it, and why it is weak.

![Web app](images/app.jpg)

## Related Work
- **YOLOv8 segmentation** [1]: single-stage detector that also predicts a mask for every object; used here in two
  sizes (n and s), starting from weights pre-trained on COCO [2].
- **Transfer learning**: fine-tuning COCO weights on a small, specialised dataset (814 damage photos) instead of
  training from scratch.
- **Dataset** [3]: public Hugging Face dataset with polygon annotations of car damage and car parts.
- **Gap:** many car-damage projects stop at detecting damage. This one links each damage to a car part and turns
  that into a graded, explained result that can be checked and changed (rules in `config.yaml`).

## Methodology
### Dataset
- Source: [DrBimmer/car-parts-and-damage-dataset](https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset)
  (814 damage photos, 998 parts photos, polygon labels). Its two folder names are swapped, so `config.yaml` maps them
  the right way round.
- Split: 70/15/15 train/val/test, seed 42 (damage 570/122/122, parts 698/150/150). Near-duplicate photos
  (perceptual hash distance of 6 bits or less) always go to the same split.
- Preprocessing: polygons converted to YOLO segmentation labels, images resized by Ultralytics (640 px damage,
  512 px parts), standard Ultralytics augmentation (mosaic, flips, colour changes).

![Dataset Sample](images/dataset_sample.jpg)

### Architecture
```
photo
  ├─► Damage model  (YOLOv8s-seg, 640 px) ─► damage outlines + type
  └─► Parts model   (YOLOv8n-seg, 512 px) ─► part outlines + name
                       │
                       ▼
        match each damage to the part it overlaps most
        (share of the part damaged, share of the visible car damaged)
                       │
                       ▼
        grading rules (config.yaml) ─► none / minor / moderate / severe + reasons
```
- Backbone/head: YOLOv8 CSPDarknet-style backbone with a segmentation head (Ultralytics); the damage model uses the
  larger "s" size (about 12 M parameters), the parts model the "n" size (about 3 M).
- Grading: rule-based, not learned. Full rules are in GRADING.md in the code repository.

| Parameter | Value |
|-----------|-------|
| Batch size | 8 (fits a 4 GB GPU) |
| Epochs | 40 (early stopping, patience 10) |
| Learning rate, optimizer | Ultralytics defaults (automatic choice) |
| Pre-trained weights | COCO (`yolov8s-seg.pt`, `yolov8n-seg.pt`) |
| Seed | 0 (deterministic), mixed precision on |

### Training Code Snippet
```python
# src/cardamage/train.py (simplified)
from ultralytics import YOLO

model = YOLO("yolov8s-seg.pt")
model.train(data="data/processed/damage/dataset.yaml", epochs=40, imgsz=640,
            batch=8, patience=10, seed=0, amp=True)
```
Run it with `python -m cardamage train --task damage` (settings come from `config.yaml`). Details and every
experiment: TRAINING.md in the code repository.

## Experiments & Results
### Metrics
All scores are on the **test** split, mask metrics (the pixel outlines), measured on a GTX 1050 Ti.

| Model | mAP@0.5 | Precision | Recall | Inference Time (ms) |
|-------|---------|-----------|--------|---------------------|
| Damage, baseline (YOLOv8n, 512 px) | 0.100 | n/a | n/a | 10 |
| **Damage, ours (YOLOv8s, 640 px)** | **0.128** | **0.248** | **0.152** | **25** |
| **Parts, ours (YOLOv8n, 512 px)** | **0.854** | **0.870** | **0.801** | **9** |

Damage-model experiments (same data and split):

| Run | Mask mAP50 | ms/photo |
|-----|-----------|----------|
| YOLOv8n, 512 px | 0.100 | 10 |
| **YOLOv8s, 640 px (used)** | **0.128** | **25** |
| YOLOv8s, 960 px | 0.127 | 89 |
| YOLOv8s, 640 px, overlap mask off | 0.128 | 26 |

Grades on the 122 test photos: 13 none, 17 minor, 33 moderate, 59 severe.

![Training Curve](images/damage_training.png)

### Demo
![Detection Demo](images/example_1088.jpg)

[Video Demo: [CSC173_Huertas_Demo.mp4](images/CSC173_Huertas_Demo.mp4)]  
[Presentation & Demo: [CSC173_Huertas_Presentation.mp4](images/CSC173_Huertas_Presentation.mp4)] 

## Discussion
- **Strengths:** the parts model is strong (0.854). Large damage (missing parts, broken parts, dents) is found
  reasonably often. Every grade comes with the rule that caused it, and all thresholds are in one config file.
- **Limitations:** the damage model is weak (0.128). It misses most small damage: at 640 px, 51% of paint chips and
  31% of scratches are under 100 pixels. Many damage outlines lie inside other damage outlines, so the same spot has
  two correct answers. "Cracked" has only 53 training examples. The grade only describes visible damage.
- **Insights:** a bigger model (YOLOv8s) helped (+28%); bigger images (960 px) did not help and were 3.5 times slower.
  The grading rules were adjusted after checking single photos, e.g. several small damages on one panel are now
  summed, so a dented panel is no longer called "only cosmetic".
- **Not finished:** merging scratch, paint chip, flaking and corrosion into one "surface damage" class was started
  but stopped after 11 of 100 epochs, so it is not part of the results.

## Ethical Considerations
- **Bias:** the dataset is small (814 damage photos) and may not match cars, lighting or damage from other regions;
  results on other cars can be worse than reported.
- **Misuse:** the grade could be mistaken for an insurance or safety decision. The app states that it covers visible
  damage only and is a screening demo. A person must make any real decision.
- **Privacy:** photos of cars can show license plates and people. Gradio keeps uploaded photos in a temporary
  folder while the app runs and the app does not save them elsewhere; use it only on photos you may share.

## Conclusion
The project delivers a complete pipeline from labelled photos to a graded, explained result, with a web app, command
line tool, tests and documentation. The parts model works well; the damage model is the weak link and limits how far
the grades can be trusted. Future directions: (1) merge the small damage classes and train longer, (2) clean up
labels that lie inside other labels, (3) collect more labelled photos, especially cracks and small damage, or train
on image tiles so small damage is larger.

## Installation
Python 3.10 or newer. A CUDA GPU is recommended for training; the app also runs on a CPU.

1. Clone the repo: `git clone https://github.com/SamHuertas/Car-Damage-Detection-and-Severity-Grading`
2. Create an environment and install:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
   pip install -e ".[dev]"
   ```
   Dependencies are listed in `pyproject.toml` (ultralytics, opencv-python, numpy, pillow, pyyaml, imagehash,
   huggingface_hub, gradio). For a GPU, install the CUDA build of PyTorch first (see pytorch.org).
3. Weights: the trained models are already in `weights/`, so the app and `predict` work without training.

### Use
```bash
python -m cardamage serve                        # web app at http://127.0.0.1:7860
python -m cardamage predict --source photo.jpg   # or a folder; writes outputs/predictions/
```

| Command | Does |
|---|---|
| `download` | fetch the dataset from Hugging Face into `data/raw/` |
| `inspect` | report the dataset's classes and counts |
| `prepare` | convert labels, group near-duplicate photos, split train/val/test |
| `train --task damage\|parts` | train a model into `runs/` |
| `evaluate --task ... --weights ...` | score a model on the test split |
| `predict --source ...` | grade photos, save annotated images and JSON |
| `serve` | start the web app (`--share` for a public link, e.g. on Colab) |

Run them as `python -m cardamage <command>`; add `--help` for options. Training on a free GPU:
`notebooks/colab_train.ipynb`.

### Files
```
config.yaml           all settings: data, training, models, app, grading rules
src/cardamage/        data, train, pipeline, grading, visualize, app, config, command line
tests/                pytest; models are replaced by stubs, so no GPU or dataset is needed
weights/              the trained models used by the app
notebooks/            Colab notebook for training
images/             pictures used in this README (in this submission folder)
README.md, TRAINING.md, GRADING.md, progress.md
```
Tests: `pytest` and `ruff check src tests`.

## References
[1] Jocher, G., Chaurasia, A., Qiu, J. "Ultralytics YOLOv8," 2023. https://github.com/ultralytics/ultralytics  
[2] Lin, T.-Y., et al. "Microsoft COCO: Common Objects in Context," ECCV, 2014.  
[3] DrBimmer. "car-parts-and-damage-dataset," Hugging Face Datasets. https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset  
[4] Abid, A., et al. "Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild," arXiv:1906.02569, 2019.

## GitHub Pages
View this project site: [https://github.com/SamHuertas/Car-Damage-Detection-and-Severity-Grading](https://github.com/SamHuertas/Car-Damage-Detection-and-Severity-Grading)
