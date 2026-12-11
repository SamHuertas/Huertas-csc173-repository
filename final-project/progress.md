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
| Dataset Preparation | ✅ Completed | 1,812 images converted to YOLO segmentation labels and split |
| Initial Training | ⏳ Not Started | Training code next |
| Baseline Evaluation | ⏳ Not Started | |
| Model Fine-tuning | ⏳ Not Started | |
| Inference & Grading | ⏳ Not Started | |
| Web App | ⏳ Not Started | |

## 1. Dataset Progress
- **Source:** [DrBimmer/car-parts-and-damage-dataset](https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset) (Hugging Face), polygon annotations in Supervisely format, photos about 800 x 600 px
- **Total images:** 1,812 (814 damage photos, 998 parts photos; two separately annotated subsets)
- **Train/Val/Test split:** 70% / 15% / 15%, seed 42
  - Damage: 570 / 122 / 122
  - Parts: 698 / 150 / 150
- **Classes implemented:**
  - Damage (8): missing part, broken part, scratch, cracked, dent, flaking, paint chip, corrosion
  - Parts (21): quarter panel, front/back wheel, back window, trunk, front/back door, rocker panel, grille, windshield, front window, headlight, back windshield, hood, fender, tail light, license plate, front/back bumper, mirror, roof
- **Preprocessing applied:**
  - Polygons converted to YOLO segmentation labels (normalized to 0..1); polygons with holes keep their outer edge (140 in parts, 4 in damage)
  - Near-duplicate photos grouped by perceptual hash (distance ≤ 6 bits): 9 parts photos and 4 damage photos; a group always stays in one split, so test photos are never copies of training photos
  - Every class appears in every split (checked automatically)
  - Resizing (512/640 px) and augmentation (mosaic, flips, colour) will be done by Ultralytics during training

**Sample data preview** (validation photos with their damage labels):
![Dataset Sample](images/dataset_sample.jpg)

**Class balance (damage, training split):** scratch 2,334 instances, dent 1,142, broken part 1,043, paint chip 978,
missing part 436, flaking 219, corrosion 202, cracked 53. Very unbalanced: "cracked" is rare.

## 2. Training Progress
Not started yet.

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Dataset folder names are swapped ("Car damages dataset" holds the parts) | ✅ Fixed | Mapped explicitly in `config.yaml`; `inspect` checks the class counts (8 and 21) |
| Polygons with holes cannot be expressed as YOLO labels | ✅ Fixed | Keep the outer edge (affects 144 of 24,851 polygons) |
| Near-duplicate photos could leak between train and test | ✅ Fixed | Perceptual-hash grouping, group-aware split |
| Class imbalance ("cracked" has 53 training instances) | ⏳ Ongoing | Noted; check per-class results after training |

## 4. Next Steps (Before Final Submission)
- [ ] Training and evaluation code
- [ ] Baseline models (YOLOv8n-seg) for damage and parts
- [ ] Larger model / experiments if the baseline is weak
- [ ] Match damage to parts and grade severity
- [ ] Web demo, demo video, final README with results
