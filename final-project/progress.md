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
| Initial Training | ✅ Completed | YOLOv8n-seg baselines |
| Baseline Evaluation | ✅ Completed | Test mask mAP50: parts 0.854, damage 0.100 |
| Model Fine-tuning | ✅ Completed | Damage YOLOv8s-seg 640 px, test mask mAP50 0.128 |
| Inference & Grading | ✅ Completed | Damage matched to parts; rule-based grade with reasons; `predict` command |
| Web App | ⏳ Not Started | Next |

## 1. Dataset Progress
- **Total images:** 1,812 (814 damage photos, 998 parts photos)
- **Train/Val/Test split:** 70% / 15% / 15% (damage 570 / 122 / 122, parts 698 / 150 / 150), seed 42
- **Classes implemented:** 8 damage classes, 21 part classes
- **Preprocessing applied:** YOLO segmentation labels, near-duplicate grouping, group-aware split; resize and Ultralytics augmentation during training

**Sample data preview:**
![Dataset Sample](images/dataset_sample.jpg)

## 2. Training Progress
No new training in this step (models: damage YOLOv8s-seg 640 px, parts YOLOv8n-seg 512 px; details in TRAINING.md).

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

**New: from detections to a grade.** Each damage is matched to the part it overlaps most, which gives the share of
that part that is damaged and the share of the whole visible car that is damaged. Rules based on a written
severity table (see GRADING.md) then give none / minor / moderate / severe and list the reasons, e.g.
"dent on back door: covers 35% of the part".

![Example](images/example_1088.jpg)

Grades on the 122 test photos: 13 none, 17 minor, 33 moderate, 59 severe (the test photos are mostly clearly damaged cars).

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| No severity labels in the dataset | ⏳ Ongoing | First tried a score (damage weight × area × part weight) with cut-offs at the 50th/85th percentile of validation scores; grades were only relative and a clearly moderate photo came out minor. Replaced it with rules from a severity table |
| "Broken/missing part" labels cover whole panels, so 72 of 122 test photos came out severe | ✅ Fixed | The "covers 60%+ of its panel" rule applies to dents only |
| A car with a destroyed front came out moderate (damage split over many detections on 2 panels) | ✅ Fixed | New rule: damage covering 10% / 25% of the visible car → moderate / severe |
| A broken headlight at confidence 0.36 was ignored when counting panels | ✅ Fixed | Panels are counted from confidence 0.3, all other rules from 0.4 |
| Two dents (22% + 18% of a fender) came out minor | ✅ Fixed | Several damages on one panel add up |
| Annotated image cluttered, labels covered each other | ✅ Fixed | Numbered badges placed apart, legend panel at the side |
| Structural / mechanical damage cannot be seen in a photo | ⚠️ Limitation | The grade states that it covers visible damage only |
| Grade thresholds not validated against human ratings | ⏳ Ongoing | Could rate ~40 photos by hand and compare |

## 4. Next Steps (Before Final Submission)
- [ ] Web app: upload a photo, see the grade, reasons and each damage
- [ ] Final README, demo video
- [ ] Improve the damage model (merge small classes, longer training)
