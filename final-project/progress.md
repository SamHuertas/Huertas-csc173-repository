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
| Initial Training | ✅ Completed | YOLOv8n-seg baselines for damage and parts |
| Baseline Evaluation | ✅ Completed | Test mask mAP50: parts 0.854, damage 0.100 |
| Model Fine-tuning | ✅ Completed | Damage: YOLOv8s-seg 640 px, test mask mAP50 0.128 (+28%); 2 more experiments did not help |
| Inference & Grading | ⏳ Not Started | Next |
| Web App | ⏳ Not Started | |

## 1. Dataset Progress
- **Total images:** 1,812 (814 damage photos, 998 parts photos)
- **Train/Val/Test split:** 70% / 15% / 15% (damage 570 / 122 / 122, parts 698 / 150 / 150), seed 42
- **Classes implemented:** 8 damage classes, 21 part classes
- **Preprocessing applied:** YOLO segmentation labels, near-duplicate grouping, group-aware split; resize (640 px damage, 512 px parts) and Ultralytics augmentation during training
- **Label audit (all 814 damage photos):** at 640 px, 51% of paint chips, 31% of scratches and 22% of flaking marks are smaller than 100 pixels; many labels lie inside another class's label (767 scratches inside dents, 496 scratches inside broken parts)

**Sample data preview:**
![Dataset Sample](images/dataset_sample.jpg)

## 2. Training Progress
Final models (weights committed in `weights/`):
- **Damage:** YOLOv8s-seg (about 12M parameters), 640 px, 40 epochs, batch 8 (1.4 h on a GTX 1050 Ti)
- **Parts:** YOLOv8n-seg, 512 px, 40 epochs (the baseline was already good)

**Training Curves (damage, YOLOv8s)**  
![Loss Curve](images/yolov8s_loss.png)  
![mAP Curve](images/yolov8s_map.png)  

Validation mAP still rises at epoch 40 while the validation loss stays flat and the training loss keeps falling,
so the model is starting to fit the training photos more than the validation photos.

**Current Metrics** (damage YOLOv8s, best epoch = 40, validation split):

| Metric | Train | Val |
|--------|-------|-----|
| Loss (box+seg+cls+dfl) | 6.21 | 10.30 |
| Mask mAP@0.5 | n/a | 0.149 |
| Mask Precision | n/a | 0.254 |
| Mask Recall | n/a | 0.172 |

**Test split, all damage runs** (mask = segmentation outlines):

| Run | Box mAP50 | Mask mAP50 | Mask mAP50-95 | ms/image |
|-----|-----------|------------|---------------|----------|
| YOLOv8n, 512 px (baseline) | 0.109 | 0.100 | 0.043 | 10 |
| **YOLOv8s, 640 px (chosen)** | **0.143** | **0.128** | **0.066** | **25** |
| YOLOv8s, 960 px | 0.148 | 0.127 | 0.067 | 89 |
| YOLOv8s, 640 px, overlap mask off | 0.147 | 0.128 | 0.070 | 26 |

Per class (YOLOv8s, test mask AP50): missing part 0.417, broken part 0.183, dent 0.141, cracked 0.140, scratch 0.043,
corrosion 0.043, paint chip 0.054, flaking 0.001. Parts model: test mask mAP50 0.854, box 0.870.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Evaluation used the config's 512 px for a 640 px model | ✅ Fixed | Added `--imgsz` to `evaluate`; re-scored |
| Confusion matrix came out all zeros | ✅ Fixed | It needs `plots=True` in validation; re-ran the evaluations |
| Training slowed down / Chrome froze | ✅ Fixed | Games and the browser shared the GPU; closed them during training |
| Small damage hard to see at 640 px | ❌ Not solved | 960 px gave no gain and is 3.5x slower; source photos are only ~800 px wide |
| Nested labels (scratch inside dent) | ❌ Not solved | Training without merged overlap masks gave the same score |
| Damage model still weak (0.128) | ⏳ Ongoing | Likely a data limit: tiny, nested, few examples. Options: merge small classes, clean nested labels, more data |

## 4. Next Steps (Before Final Submission)
- [ ] Match each damage to a car part and grade the photo
- [ ] `predict` command that saves annotated images and JSON
- [ ] Web demo, demo video, final README with results
- [ ] Later: try merging the small damage classes
