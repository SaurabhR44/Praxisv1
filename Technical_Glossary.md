# AI Action Analysis PRO - Technical Glossary
If the judges ask about how certain things work under the hood, here is the exact terminology you can use to explain your system:

## 1. Computer Vision & AI Models
*   **Pose Estimation:** The AI task of detecting human figures in images and video, pinpointing the exact coordinates of specific body parts (joints).
*   **YOLO (You Only Look Once):** The state-of-the-art object detection architecture we are using (`YOLOv11n-pose`). It analyzes the entire image in one forward pass, making it incredibly fast for real-time video.
*   **Edge Inference:** Running the AI model locally on the hardware directly capturing the video (like a camera module or local laptop) instead of sending the heavy video file over the internet to a cloud server.
*   **COCO Format / 17-Keypoints:** The standardized map of the human skeleton used by our AI model. It maps exactly 17 points (Nose, Eyes, Shoulders, Elbows, Wrists, Hips, Knees, Ankles).
*   **Pseudo-Labeling:** The process we used to automatically generate training coordinates for the older UCF Sports dataset by running YOLO over it.

## 2. The Biomechanical Engine
*   **Golden Signature / Golden Trajectory:** The mathematical baseline representing "perfect" or "expert" form. We generated these by averaging hundreds of examples from the UCF Sports dataset.
*   **Temporal Normalization / Phase Alignment:** Since amateur videos run at different speeds than expert videos (e.g., a slow runner vs a fast runner), the engine "stretches" or "shrinks" the user's video timeline mathematically so they lock into the exact same 100-frame cycle as the expert model.
*   **Vertical Oscillation:** The up-and-down "bouncing" motion (specifically of the Hip-Y coordinate) used to track the rhythm of a horseback rider.
*   **Vector Angle:** Used for the "Amateur Lean". It is the mathematically calculated angle between gravity (a straight vertical line) and a line drawn straight from the rider's shoulder to their hip.

## 3. Statistical Analysis
*   **Z-Score (Standard Deviation):** Instead of using hardcoded rules (like "the knee must bend 90 degrees"), the AI uses a standard deviation threshold (Z > 1.1 or 1.5). This means the system adaptively detects when a user's joint deviates *statistically* too far from what is generally normal for all professional athletes.
*   **Scale-Invariant Geometry:** Using angles (degrees) rather than physical distances (pixels) to grade performance. This ensures the math works perfectly whether the person is standing 10 feet from the camera or 100 feet away.

## 4. Architecture & UI
*   **UDP Payload:** A fast network protocol used to send the skeletal coordinates from the camera to the dashboard. UDP is "fire-and-forget", meaning it doesn't wait to check if packets arrived safely (like TCP does). This prevents buffering and ensures true, zero-latency real-time tracking for live sports broadcasting.
*   **Alpha Blending / Semi-Transparent Glass UI:** The programmatic math (using `cv2.addWeighted`) used to mix the dark HUD boxes with the video, allowing the viewer to see the athlete through a 40%-transparent black overlay.
*   **Pre-Inference Downscaling:** The speed hack where we aggressively shrink high-resolution raw 4K video frames down to exactly 1000 pixels *before* passing them to the AI, ensuring a smooth 60 FPS processing rate without lagging.




