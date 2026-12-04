# CSC173 Deep Computer Vision Project Proposal
**Student:** Sam Alexis G. Huertas, 2023-0282  
**Date:** December 4, 2026

## 1. Project Title
Car Damage Detection and Severity Grading from Photos Using YOLO

## 2. Problem Statement
After a minor accident, insurers and repair shops usually assess car damage by hand, which is slow and varies from one inspector to another. Drivers also struggle to tell whether a dent or crack is cosmetic or serious, and photos sent for claims are often unclear about what is damaged and how badly. This project builds a computer vision system that finds damage in an ordinary photo of a car, identifies the damage type and which car part it is on (for example, "scratch on the front bumper"), and gives a simple minor, moderate, or severe grade. The goal is a fast first screening step that helps people decide what to do next, not a replacement for a human assessor.

## 3. Objectives
- Develop and train a deep computer vision model that detects car damage and car parts
- Implement a complete training pipeline including data preprocessing, model training, validation, and evaluation.
- Add a simple severity grade (minor, moderate, or severe) to each photo based on the detections.

## 4. Dataset Plan
- **Source:** [car-parts-and-damage-dataset on Hugging Face](https://huggingface.co/datasets/DrBimmer/car-parts-and-damage-dataset) (DrBimmer). It has 1,812 images (998 car-part images and 814 car-damage images) with 24,851 polygon annotations.
- **Classes:** 21 car-part classes (such as door, bumper, hood, headlight, and fender) and 8 damage classes (dent, cracked, scratch, flaking, broken part, paint chip, missing part, and corrosion).
- **Annotations:** Polygon masks, which are converted to YOLO segmentation format with a short script.
- **Split:** The dataset comes as a single training split, so I will make my own 70/15/15 split. Near-duplicate images are found first (for example with perceptual hashing) and kept on the same side of the split, so the test score is not inflated. The split is fixed with a random seed.
- **Acquisition:** Download the files from the Hugging Face page (about 3.3 GB)

## 5. Technical Approach

**Architecture sketch.** Two segmentation models are trained: one for car parts and one for damage. At test time, a car photo goes through both models, the damage masks are matched to the part masks they overlap, and the result is turned into a severity grade.

```
Training (once)
Parts images  -> Augment -> Fine-tune YOLOv8-seg -> Parts model
Damage images -> Augment -> Fine-tune YOLOv8-seg -> Damage model
                                                      |
                                                      v  saved weights
Inference (per photo)                                 |
Car photo -> Parts model  \
                           -> Mask overlap -> Severity score -> Graded photo
Car photo -> Damage model /   (damaged part)                   ("scratch on front bumper: minor")
```

- **Model:** YOLOv8s-seg fine-tuned from COCO-pretrained weights, compared with the smaller YOLOv8n-seg on accuracy and speed.
- **Framework:** PyTorch with the Ultralytics YOLO library, plus OpenCV for drawing results.
- **Hardware:** Google Colab with a free T4 GPU, mixed-precision training, and checkpoints saved to Google Drive.
- **Training:** 50 to 100 epochs with early stopping on validation mAP. Default augmentations (mosaic, color shifts, scaling, flips) are used.


## 6. Expected Challenges & Mitigations
- **Challenge:** The dataset is small (814 damage images across 8 classes), so some classes have few examples.
    - **Solution:** Fine-tune from pretrained weights, use augmentation, and report per-class results so rare classes are not hidden by the average.
- **Challenge:** The dataset has no official validation or test split, and near-duplicate images could leak across splits.
    - **Solution:** Make a fixed split after grouping near-duplicates together, and report results on the held-out test split only once.
- **Challenge:** Parts and damage seem to be labeled on separate images, so the damaged part cannot be scored automatically.
    - **Solution:** Use mask overlap as a simple, transparent method, and show example outputs without claiming an accuracy score.
- **Challenge:** Reflections, dirt, shadows, and stickers look like damage.
    - **Solution:** Use brightness and contrast augmentation, review false positives, and describe the common confusions in the error analysis.

