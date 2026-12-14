# CSC173 Deep Computer Vision Project Progress Report
**Student:** Sam Alexis G. Huertas, 2023-0282 
**Date:** 2026-12-07  
**Repository:** [https://github.com/SamHuertas/Huertas-csc173-repository/tree/main/final-project](https://github.com/SamHuertas/Huertas-csc173-repository/tree/main/final-project)  

**Project:** Car damage detection and severity grading. Two YOLOv8 instance-segmentation models find the damage
(8 types) and the car parts (21 parts) in one photo; each damage is matched to its part and the photo is graded
none / minor / moderate / severe.

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 1,812 images converted and split |
| Initial Training | ✅ Completed | YOLOv8n-seg baselines |
| Baseline Evaluation | ✅ Completed | Test mask mAP50: parts 0.854, damage 0.100 |
| Model Fine-tuning | ✅ Completed | Damage YOLOv8s-seg 640 px, test mask mAP50 0.128 |
| Inference & Grading | ✅ Completed | Rule-based grade with reasons |
| Web App | ✅ Completed | Gradio app with hover highlighting; complete working version (v2) |

## 1. Dataset Progress
- **Total images:** 1,812 (814 damage photos, 998 parts photos)
- **Train/Val/Test split:** 70% / 15% / 15% (damage 570 / 122 / 122, parts 698 / 150 / 150), seed 42
- **Classes implemented:** 8 damage classes, 21 part classes
- **Preprocessing applied:** YOLO segmentation labels, near-duplicate grouping, group-aware split; resize and Ultralytics augmentation during training

**Sample data preview:**
![Dataset Sample](images/dataset_sample.jpg)

## 2. Training Progress
Final state of v2. No further training was run for this version.

**Training Curves (damage, YOLOv8s)**  
![Loss Curve](images/yolov8s_loss.png)
![mAP Curve](images/yolov8s_map.png)

**Current Metrics** (damage YOLOv8s, validation split, best epoch):

| Metric | Train | Val |
|--------|-------|-----|
| Loss (box+seg+cls+dfl) | 6.21 | 10.30 |
| Mask mAP@0.5 | n/a | 0.149 |
| Mask Precision | n/a | 0.254 |
| Mask Recall | n/a | 0.172 |

Test split: damage mask mAP50 0.128, parts mask mAP50 0.854.

**New: web app** (`python -m cardamage serve`). Upload a photo; the app shows the photo untouched with the damage
outlines on a separate layer, the grade with its reasons, and one numbered row per damage. Hovering a row (or the
damage in the photo) highlights it and greys out the others.

![Web app](images/app.jpg)

Also added: Colab notebook for training on a free GPU, complete README.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Drawing labels on the photo lost detail and overlapping outlines hid each other | ✅ Fixed | Photo shown untouched; outlines in a transparent SVG layer, highlighted on hover (pure CSS, no scripts) |
| Many damages on one photo crowd the legend | ✅ Fixed | Numbered, colour-matched legend in a grid next to the photo |
| Users might read the grade as an insurance or safety verdict | ✅ Fixed | The app says the grade covers visible damage only and is a screening demo |

## 4. Next Steps (Before Final Submission)
- [x] Final results in README
- [x] Complete working version (v2): data pipeline, two models, grading rules, web app, tests
- [ ] Record 5-min demo video

