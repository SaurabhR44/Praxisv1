# Phase 1: AI Dataset Preparation & Pseudo-Label Generation

Before we could build the real-time "Red Spot" Biomechanical Analysis engine, we needed a massive repository of mathematical ground truth. We needed to know exactly what a "perfect" or "expert" action looked like. 

Since the original **UCF101 Action Recognition Dataset** only comes with action labels (e.g., "This video is Walking") and *does not* include skeletal coordinates, we had to engineer a custom data-processing pipeline to extract 17-keypoint skeletons for every single frame of the dataset.

Here is the exact pipeline we executed to generate our mathematical "Golden Signatures".

---

## 1. Raw Dataset Normalization & Cleansing
To ensure the AI could learn without being biased by different camera resolutions or aspect ratios:
*   We extracted **5,224 individual image frames** across 7 distinct action classes (Walking, Run-Side, Riding-Horse, Golf-Swing-Back, Kicking-Front, Lifting, SkateBoarding).
*   We mathematically calculated the scale factors and used **Letterboxing (Zero-Padding)** to preserve the exact physical aspect ratio of the athletes. 
*   We resized 100% of the dataset to exactly **640x640 pixels**.

## 2. Zero-Shot Pseudo-Label Generation (`YOLOv11n-pose.pt`)
To train the statistical engine, we needed human coordinates.
*   We ran a highly sophisticated edge-detection script using Ultralytics `YOLOv11n-pose.pt`.
*   We passed every single one of the 5,224 images into the model. The AI successfully identified the athletes and extracted the COCO-format 17-point skeletal array for each frame.
*   We generated custom `.txt` annotation files for every image matching the exact YOLO training format (`class_id x_center y_center width height p1_x p1_y ... p17_y`).

## 3. Strict Dataset Splitting & Indexing
To ensure our engine was incredibly robust, we re-organized the data into a professional Machine Learning project structure:
*   We renamed all folders to fix index gaps (Classes 0 through 6).
*   We randomly split the massive 5,224 image dataset into an **80/20 train/val split**.
*   We ran customized verification scripts to ensure 100% matching: Every single `.jpg` image had a perfectly matching `.txt` annotation file on the exact same scale, with no orphaned data.
*   We consolidated everything under `datasets_latest2/` with a clean `data.yaml` manifest.

## 4. Crafting the "Golden Signatures"
With 5,000+ perfectly tracked skeletons, we could now teach the computer what "expert" form looks like:
*   We mathematically extracted the vital biomechanical angles (e.g., Left Knee Angle, Left Hip Angle) from the data.
*   Because runners in the dataset ran at different speeds, we used Python (`scipy.interpolate`) to do **Temporal Normalization**. We mathematically "stretched" and "shrunk" everyone's gait cycle so it mapped perfectly to a standardized 100-frame time grid.
*   Finally, we calculated the **Mean (Average Curve)** and **Standard Deviation** for every single joint across the dataset. 

This final step output the `gait_signatures.json` file. This raw math is the "DNA" of the expert athletes that powers the real-time Z-Score analysis in our live dashboard!



