import cv2
import numpy as np
import os
import json
from ultralytics import YOLO
from scipy.interpolate import interp1d

# ==========================================
# 1. CORE BIOMECHANICS ENGINE
# ==========================================

def calculate_angle(p1, p2, p3):
    """Calculates the angle at p2 between p1 and p3."""
    a = np.array(p1[:2])
    b = np.array(p2[:2])
    c = np.array(p3[:2])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

def get_rider_angles(kpts):
    """Refined rider-specific metrics: [L_Hip, L_Knee, Torso_Lean, Hip_Y]"""
    l_hip = calculate_angle(kpts[5], kpts[11], kpts[13])
    l_knee = calculate_angle(kpts[11], kpts[13], kpts[15])
    
    # Torso Lean: Angle between Shoulder-Hip and Vertical [0, -1]
    sh_vec = kpts[5][:2] - kpts[11][:2]
    vert_vec = np.array([0, -1])
    cos_lean = np.dot(sh_vec, vert_vec) / (np.linalg.norm(sh_vec) + 1e-6)
    torso_lean = np.degrees(np.arccos(np.clip(cos_lean, -1.0, 1.0)))
    
    # Hip Y normalized by torso length (roughly)
    hip_y = kpts[11][1] / (np.linalg.norm(sh_vec) + 1e-6)
    return [l_hip, l_knee, torso_lean, hip_y]

def get_biomechanical_angles(kpts, class_name):
    """Extracts joint angles based on action class."""
    if class_name == "Riding-Horse":
        return get_rider_angles(kpts)
    
    # Default Walking/Running
    l_hip = calculate_angle(kpts[5], kpts[11], kpts[13])
    r_hip = calculate_angle(kpts[6], kpts[12], kpts[14])
    l_knee = calculate_angle(kpts[11], kpts[13], kpts[15])
    r_knee = calculate_angle(kpts[12], kpts[14], kpts[16])
    return [l_hip, r_hip, l_knee, r_knee]

def score_sequence(kpts_sequence, class_name, golden_sigs_path="gait_signatures.json"):
    """Unified scoring engine: Normalizes sequence and compares to Golden Signature."""
    if not os.path.exists(golden_sigs_path):
        return None, "Error: Signature file missing.", [0.0]*4
        
    with open(golden_sigs_path, 'r') as f:
        sigs = json.load(f)
    
    if class_name not in sigs:
        return None, f"Error: No signature for {class_name}", [0.0]*4
        
    gold = sigs[class_name]
    mean_curves = np.array(gold["mean"]).T # (4, 100)
    std_curves = np.array(gold["std"]).T   # (4, 100)
    
    # 1. Calculate angles for each frame
    angles_list = [get_biomechanical_angles(k, class_name) for k in kpts_sequence]
    angles_arr = np.array(angles_list).T # (4, N)
    
    # 2. Temporal Normalization to 100 frames
    n_frames = angles_arr.shape[1]
    x_old = np.linspace(0, 1, n_frames)
    x_new = np.linspace(0, 1, 100)
    resampled = np.zeros((4, 100))
    for i in range(4):
        f_int = interp1d(x_old, angles_arr[i], kind='linear')
        resampled[i] = f_int(x_new)
        
    # 3. Z-Score Deviation Scoring
    # dev = abs(input - mean) / std
    deviations = np.abs(resampled - mean_curves) / (std_curves + 1e-6)
    
    # Per-joint average deviation (to find the "worst" joint)
    joint_devs = np.mean(deviations, axis=1) # [L_Hip, R_Hip, L_Knee, R_Knee]
    
    # Overall score (0-100)
    avg_dev = np.mean(deviations)
    score = max(0, 100 - (avg_dev * 10)) # Scale factor chosen for realistic grading
    
    # 4. Feedback Generation
    joints = ["L_Hip", "R_Hip", "L_Knee", "R_Knee"]
    if class_name == "Riding-Horse":
        joints = ["L_Hip", "L_Knee", "Torso_Lean", "Seat_Y"]
    
    worst_idx = np.argmax(joint_devs)
    feedback = f"Action: {class_name}\n"
    
    # 5. POSTURE SPECIAL CASE: Amateur Lean Detection
    if class_name == "Riding-Horse":
        avg_lean = np.mean(resampled[2]) # Resampled[2] is Torso Lean for riders
        if avg_lean > 25.0: # Leaning more than 25 degrees from vertical
            feedback += "WARNING: Significant Amateur Lean Detected (>25°)\n"
            score -= 10 # Posture penalty
            
    feedback += f"Final Performance Score: {max(0, score):.1f}/100\n"
    feedback += f"Primary Critique: Your {joints[worst_idx]} shows the highest deviation from perfect form.\n"
    
    if score > 85: feedback += "Assessment: Excellent movement quality and coordination."
    elif score > 60: feedback += "Assessment: Good performance, focus on consistency."
    else: feedback += "Assessment: Significant deviation detected. Compare with reference."
    
    return score, feedback, joint_devs.tolist()

# ==========================================
# 2. LIVE DASHBOARD & VISUALIZATION
# ==========================================

JOINT_MAP = {"L_Hip": 11, "R_Hip": 12, "L_Knee": 13, "R_Knee": 14}
SKELETON = [
    [15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6],
    [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]
]

def draw_visuals(frame, score, feedback, current_joint_devs, kpts, class_name, force_error=False):
    h, w = frame.shape[:2]
    # Sensitivity: 1.1 is strict and precise.
    DEV_THRESHOLD = 1.1 
    
    if class_name == "Riding-Horse":
        joints_list = ["L_Hip", "L_Knee", "Torso_Lean", "Seat_Y"]
        joint_indices = [11, 13, 5, 11]
    else:
        joints_list = ["L_Hip", "R_Hip", "L_Knee", "R_Knee"]
        joint_indices = [11, 12, 13, 14]
    
    status_text = "STATUS: FORM SOLID"
    status_color = (0, 255, 0)
    bad_indices = [joint_indices[i] for i, d in enumerate(current_joint_devs) if d > DEV_THRESHOLD]
    
    if force_error or len(bad_indices) > 0:
        status_text = "STATUS: ERROR DETECTED!"
        status_color = (0, 0, 255)
        if force_error: bad_indices = [11, 12, 13, 14, 5, 6] # Force multiple red spots
    
    # 1. Overlay semi-transparent 'glass' backgrounds
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (int(w*0.8), 105), (0,0,0), -1)
    
    fb_lines = feedback.split('\n')
    fb_len = len(fb_lines)
    box_h = 20 + (fb_len * 25)
    cv2.rectangle(overlay, (10, 115), (int(w*0.8), 115 + box_h), (0,0,0), -1)
    
    # Blend the overlay with the original frame (40% darkness)
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    # 2. Draw solid text over it for high visibility without blocking video
    cv2.putText(frame, f"SCORE: {max(0, score):.1f}", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,255,255), 4)
    cv2.putText(frame, status_text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    
    for i, line in enumerate(fb_lines):
        color = (0, 255, 0)
        if "WARNING" in line: color = (0, 0, 255)
        cv2.putText(frame, line, (20, 145 + i*22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # 2. Skeleton Highlighting
    for edge in SKELETON:
        p1, p2 = kpts[edge[0]], kpts[edge[1]]
        if p1[2] > 0.5 and p2[2] > 0.5:
            color = (0, 255, 0)
            if edge[0] in bad_indices or edge[1] in bad_indices: color = (0, 0, 255) 
            cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, 3 if color == (0,255,0) else 6)
            
    # 3. Join Error Circles (Bad joints on top with glow)
    for idx, p in enumerate(kpts):
        if p[2] > 0.5 and idx not in bad_indices:
            cv2.circle(frame, (int(p[0]), int(p[1])), 5, (0, 255, 0), -1)
            
    for idx in bad_indices:
        p = kpts[idx]
        if p[2] > 0.5:
            # Multi-layer glow for visibility
            cv2.circle(frame, (int(p[0]), int(p[1])), 15, (0, 0, 255), 2)  # Outer ring
            cv2.circle(frame, (int(p[0]), int(p[1])), 10, (0, 0, 255), -1) # Core
            cv2.circle(frame, (int(p[0]), int(p[1])), 4, (255, 255, 255), -1) # White center

def main(source, class_name="Walking"):
    model = YOLO("yolo11n-pose.pt")
    cap = cv2.VideoCapture(source)
    kpts_buffer = []
    buffer_size = 60
    
    score, feedback, devs = 0.0, "Analyzing...", [0.0]*4
    force_err = False
    
    print(f"Starting Demo: {class_name}. Press 't' to force-trigger an error highlight.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        # SPEED & HUD NORMALIZATION HACK:
        # Resize immediately! YOLO runs faster on smaller frames, and our HUD text
        # scaling won't get tiny if the video is natively 4K.
        max_w, max_h = 1000, 800
        h, w = frame.shape[:2]
        
        scale_w = max_w / w
        scale_h = max_h / h
        scale = min(scale_w, scale_h)
        
        new_w, new_h = int(w * scale), int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))
        
        # Inference is now FAST because frame is smaller
        results = model(frame, verbose=False)
        if results and len(results[0].keypoints.data) > 0:
            kpts = results[0].keypoints.data[0].cpu().numpy()
            kpts_buffer.append(kpts)
            if len(kpts_buffer) > buffer_size: kpts_buffer.pop(0)
            
            if len(kpts_buffer) == buffer_size and int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % 15 == 0:
                score, feedback, devs = score_sequence(kpts_buffer, class_name)
                print(f"Update: Score={score:.1f}, MaxDev={max(devs):.2f}")
            
            draw_visuals(frame, score, feedback, devs, kpts, class_name, force_error=force_err)

        # Center the resized frame in a black canvas to keep window size perfectly steady
        canvas = np.zeros((max_h, max_w, 3), dtype=np.uint8)
        y_ofs = (max_h - new_h) // 2
        x_ofs = (max_w - new_w) // 2
        canvas[y_ofs:y_ofs+new_h, x_ofs:x_ofs+new_w] = frame

        cv2.imshow("AI Motion Analysis PRO - Diagnostic Mode", canvas)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('t'): 
            force_err = not force_err
            print(f"Diagnostic Mode: Force Highlight = {force_err}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Test on horse_riding_leaning.mp4
    main(r"E:\praxis_dataset2\horse_riding_leaning.mp4", "Riding-Horse")







