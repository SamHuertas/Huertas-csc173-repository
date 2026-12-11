# CSC173 Deep Computer Vision Project Progress Report
**Student:** Sam Alexis G. Huertas, 2023-0282 
**Date:** 2026-12-07  
**Repository:** [https://github.com/SamHuertas/Car-Damage-Detection-and-Severity-Grading](https://github.com/SamHuertas/Car-Damage-Detection-and-Severity-Grading)  

**Project:** Car damage detection and severity grading. Two YOLOv8 instance-segmentation models find the damage
(8 types) and the car parts (21 parts) in one photo; each damage is matched to its part and the photo is graded
none / minor / moderate / severe.

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 1,812 images converted and split |
| Initial Training | ✅ Completed | YOLOv8n-seg baselines: damage 25 epochs (early stop), parts 40 epochs |
| Baseline Evaluation | ✅ Completed | Test mask mAP50: parts 0.854, damage 0.100 |
| Model Fine-tuning | ⏳ In Progress | Damage model is weak; trying YOLOv8s at 640 px |
| Inference & Grading | ⏳ Not Started | |
| Web App | ⏳ Not Started | |

## 1. Dataset Progress
- **Total images:** 1,812 (814 damage photos, 998 parts photos)
- **Train/Val/Test split:** 70% / 15% / 15% (damage 570 / 122 / 122, parts 698 / 150 / 150), seed 42
- **Classes implemented:** 8 damage classes, 21 part classes
- **Preprocessing applied:** YOLO segmentation labels, near-duplicate grouping, group-aware split; resize to 512 px and Ultralytics augmentation (mosaic, flips, HSV colour) during training

**Sample data preview:**
![Dataset Sample](images/dataset_sample.jpg)

## 2. Training Progress
Baselines: YOLOv8n-seg (COCO-pretrained, about 3M parameters) for both models, 512 px, batch 8, up to 40 epochs,
early stopping after 10 epochs without improvement, seed 0, mixed precision. Trained on an NVIDIA GTX 1050 Ti (4 GB).

**Training Curves**
![Loss Curve](images/baseline_loss.png)
![mAP Curve](images/baseline_map.png)

**Current Metrics** (best epoch on the validation split; mask = segmentation outlines):

| Metric | Damage: Train | Damage: Val | Parts: Train | Parts: Val |
|--------|---------------|-------------|--------------|------------|
| Loss (box+seg+cls+dfl) | 9.18 | 10.17 | 3.69 | 4.08 |
| Mask mAP@0.5 | n/a | 0.104 | n/a | 0.854 |
| Mask Precision | n/a | 0.232 | n/a | 0.880 |
| Mask Recall | n/a | 0.148 | n/a | 0.810 |

YOLO only computes mAP, precision and recall on the validation split, not on the training split.

**Test split** (used once): parts mask mAP50 **0.854**, damage mask mAP50 **0.100** (box 0.109).

The parts model is good. The damage model is weak, especially on small damage (scratch, paint chip, flaking).

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Colab: package install failed, then `ModuleNotFoundError: cardamage.data` | ✅ Fixed | Zip script skipped every folder named "data"; now only the top-level data folder is skipped |
| Colab sessions slow and disconnecting | ✅ Fixed | Train on the local GPU instead (Colab notebook kept for later) |
| PyTorch installed without CUDA | ✅ Fixed | Installed the CUDA 12.6 build |
| `polars` crashed with "Illegal instruction" (CPU without AVX2) | ✅ Fixed | Replaced with `polars-lts-cpu` |
| Only 4 GB of GPU memory | ✅ Fixed | Batch 8, 512 px, YOLOv8n for the baselines |
| Parts training stopped mid-run (PC went to sleep) | ✅ Fixed | Added `--resume` to continue from `last.pt` |
| Damage model weak (mask mAP50 0.100) | ⏳ Ongoing | Next: larger model (YOLOv8s) and 640 px |

## 4. Next Steps (Before Final Submission)
- [ ] Train YOLOv8s-seg at 640 px for damage and compare with the baseline
- [ ] Look into why the damage model is weak (labels, object size)
- [ ] Match damage to parts and grade severity
- [ ] Web demo, demo video, final README with results
