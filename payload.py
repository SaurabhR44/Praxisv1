import socket
import json
import base64
import cv2
import numpy as np
import time
import os
from ultralytics import YOLO
from scipy.interpolate import interp1d

# ==========================================
# !! PLUG YOUR MODEL IN HERE !!
# ==========================================
# Your trained exp-3.pt runs locally on the decoded UDP frame
# to determine the action class (Walking / Running / Riding-Horse)
ACTION_MODEL_PATH = r"E:\praxis_dataset2\exp-3.pt"   # <-- change path if needed
GAIT_SIGNATURES_PATH = r"E:\praxis_dataset2\gait_signatures.json"

# Class index → Action class name (edit to match how YOU trained exp-3.pt)
CLASS_MAP = {
    0: "Walking",
    1: "Running",
    2: "Riding-Horse",
}

# ==========================================
# 1. CORE BIOMECHANICS ENGINE
# ==========================================

def calculate_angle(p1, p2, p3):
    a = np.array(p1[:2])
    b = np.array(p2[:2])
    c = np.array(p3[:2])
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

def get_rider_angles(kpts):
    l_hip   = calculate_angle(kpts[5],  kpts[11], kpts[13])
    l_knee  = calculate_angle(kpts[11], kpts[13], kpts[15])
    sh_vec  = kpts[5][:2] - kpts[11][:2]
    vert    = np.array([0, -1])
    cos_l   = np.dot(sh_vec, vert) / (np.linalg.norm(sh_vec) + 1e-6)
    torso   = np.degrees(np.arccos(np.clip(cos_l, -1.0, 1.0)))
    hip_y   = kpts[11][1] / (np.linalg.norm(sh_vec) + 1e-6)
    return [l_hip, l_knee, torso, hip_y]

def get_biomechanical_angles(kpts, class_name):
    if class_name == "Riding-Horse":
        return get_rider_angles(kpts)
    l_hip  = calculate_angle(kpts[5],  kpts[11], kpts[13])
    r_hip  = calculate_angle(kpts[6],  kpts[12], kpts[14])
    l_knee = calculate_angle(kpts[11], kpts[13], kpts[15])
    r_knee = calculate_angle(kpts[12], kpts[14], kpts[16])
    return [l_hip, r_hip, l_knee, r_knee]

def score_sequence(kpts_sequence, class_name):
    if not os.path.exists(GAIT_SIGNATURES_PATH):
        return 0.0, "Error: gait_signatures.json missing.", [0.0]*4
    with open(GAIT_SIGNATURES_PATH, 'r') as f:
        sigs = json.load(f)
    if class_name not in sigs:
        return 0.0, f"No signature for {class_name}", [0.0]*4

    gold       = sigs[class_name]
    mean_curves = np.array(gold["mean"]).T   # (4, 100)
    std_curves  = np.array(gold["std"]).T    # (4, 100)

    angles_list = [get_biomechanical_angles(k, class_name) for k in kpts_sequence]
    angles_arr  = np.array(angles_list).T    # (4, N)

    n = angles_arr.shape[1]
    x_old, x_new = np.linspace(0, 1, n), np.linspace(0, 1, 100)
    resampled = np.zeros((4, 100))
    for i in range(4):
        resampled[i] = interp1d(x_old, angles_arr[i], kind='linear')(x_new)

    deviations = np.abs(resampled - mean_curves) / (std_curves + 1e-6)
    joint_devs  = np.mean(deviations, axis=1)
    avg_dev     = np.mean(deviations)
    score       = max(0.0, 100.0 - avg_dev * 10)

    joints = ["L_Hip", "R_Hip", "L_Knee", "R_Knee"]
    if class_name == "Riding-Horse":
        joints = ["L_Hip", "L_Knee", "Torso_Lean", "Seat_Y"]
        if np.mean(resampled[2]) > 25.0:
            score -= 10
            
    worst = int(np.argmax(joint_devs))
    fb  = f"Action: {class_name}\n"
    fb += f"Score: {max(0,score):.1f}/100\n"
    fb += f"Critique: {joints[worst]} deviates most.\n"
    if score > 85:   fb += "Excellent form!"
    elif score > 60: fb += "Good - focus on consistency."
    else:            fb += "Significant deviation detected."

    return score, fb, joint_devs.tolist()

# ==========================================
# 2. HUD VISUALIZATION
# ==========================================

SKELETON = [
    [15,13],[13,11],[16,14],[14,12],[11,12],[5,11],[6,12],[5,6],
    [5,7],[6,8],[7,9],[8,10],[1,2],[0,1],[0,2],[1,3],[2,4],[3,5],[4,6]
]

def draw_visuals(frame, score, feedback, joint_devs, kpts, class_name, fps=0.0, force_error=False):
    h, w = frame.shape[:2]
    DEV_THRESHOLD = 1.1

    joint_indices = [11,13,5,11] if class_name == "Riding-Horse" else [11,12,13,14]
    bad_indices   = [joint_indices[i] for i,d in enumerate(joint_devs) if d > DEV_THRESHOLD]
    if force_error: bad_indices = [11,12,13,14,5,6]

    status_txt   = "STATUS: ERROR DETECTED!" if (force_error or bad_indices) else "STATUS: FORM SOLID"
    status_color = (0,0,255) if (force_error or bad_indices) else (0,255,0)

    # Semi-transparent glass HUD panels
    overlay = frame.copy()
    cv2.rectangle(overlay, (10,10), (int(w*0.85), 110), (0,0,0), -1)
    fb_lines = feedback.split('\n')
    cv2.rectangle(overlay, (10,120), (int(w*0.85), 120+len(fb_lines)*26+10), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    # Score + Status
    cv2.putText(frame, f"SCORE: {max(0,score):.1f}", (20,65), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255,255,255), 5)
    cv2.putText(frame, status_txt, (20,100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w-130, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    for i, line in enumerate(fb_lines):
        color = (0,0,255) if "WARNING" in line else (0,255,0)
        cv2.putText(frame, line, (20, 148+i*26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if kpts is None or len(kpts) != 17:
        return

    # Skeleton bones
    for edge in SKELETON:
        p1, p2 = kpts[edge[0]], kpts[edge[1]]
        if p1[2] > 0.1 and p2[2] > 0.1:
            col = (0,0,255) if (edge[0] in bad_indices or edge[1] in bad_indices) else (0,255,0)
            thickness = 6 if col == (0,0,255) else 3
            cv2.line(frame, (int(p1[0]),int(p1[1])), (int(p2[0]),int(p2[1])), col, thickness)

    # Normal joints
    for idx, p in enumerate(kpts):
        if p[2] > 0.1 and idx not in bad_indices:
            cv2.circle(frame, (int(p[0]),int(p[1])), 5, (0,255,0), -1)

    # Red-glow error joints
    for idx in bad_indices:
        p = kpts[idx]
        if p[2] > 0.1:
            cv2.circle(frame, (int(p[0]),int(p[1])), 18, (0,0,255), 2)
            cv2.circle(frame, (int(p[0]),int(p[1])), 11, (0,0,255), -1)
            cv2.circle(frame, (int(p[0]),int(p[1])), 4,  (255,255,255), -1)

# ==========================================
# 3. LOAD LOCAL ACTION CLASSIFIER
# ==========================================

action_model = None
if os.path.exists(ACTION_MODEL_PATH):
    print(f"Loading action classifier: {ACTION_MODEL_PATH}")
    action_model = YOLO(ACTION_MODEL_PATH)
    print("Action classifier ready.")
else:
    print(f"[WARNING] exp-3.pt not found at: {ACTION_MODEL_PATH}")
    print("Defaulting to 'Walking'. Update ACTION_MODEL_PATH at the top of this file.")

# ==========================================
# 4. UDP PIPELINE
# ==========================================

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
print("==============================================")
print(" Red Spot Action Analysis PRO — UDP LIVE FEED")
print(" Listening on port 5005...")
print(" Press 'T' to toggle force-error | 'Q' to quit")
print("==============================================")

prev_time    = time.time()
fps          = 0.0
kpts_buffer  = []
buffer_size  = 60
frame_count  = 0
score        = 0.0
feedback     = "Collecting movement data..."
devs         = [0.0]*4
current_class = "Walking"
force_err    = False

while True:
    try:
        data, addr = sock.recvfrom(131072)
        payload = json.loads(data.decode('utf-8'))

        # --- Extract image ---
        image = payload.get('image') or payload.get('base64')
        if not image:
            raw = payload.get("raw", {})
            if "data" in raw:
                image = raw["data"].get("image")

        keypoints  = payload.get('keypoints', [])
        detections = payload.get('detections', [])

        if not image:
            continue

        img_bytes = base64.b64decode(image)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if frame is None:
            continue

        h_frame, w_frame = frame.shape[:2]
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time
        frame_count += 1

        # --- ACTION CLASS DETECTION via exp-3.pt ---
        if action_model is not None:
            try:
                results = action_model(frame, verbose=False)
                if results and len(results[0].boxes) > 0:
                    cls_id = int(results[0].boxes.cls[0].item())
                    current_class = CLASS_MAP.get(cls_id, "Walking")
            except Exception as e:
                pass  # Keep last known class on error

        # --- Draw bounding boxes (from payload detections if any) ---
        for det in detections:
            lbl  = det.get('label', '')
            conf = det.get('confidence', 0)
            box  = det.get('box', {})
            x, y, w, h = box.get('x',0), box.get('y',0), box.get('w',0), box.get('h',0)
            x1,y1 = max(0,int(x-w/2)), max(0,int(y-h/2))
            x2,y2 = min(w_frame,int(x+w/2)), min(h_frame,int(y+h/2))
            col = (0,255,0) if conf>=70 else (0,255,255) if conf>=40 else (0,0,255)
            cv2.rectangle(frame, (x1,y1), (x2,y2), col, 2)
            cv2.putText(frame, f"{lbl} {conf}%", (x1+4, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)

        # --- Parse UDP keypoints into (17,3) NumPy array ---
        parsed_kpts = None
        if keypoints and isinstance(keypoints, list) and len(keypoints) == 17:
            kpts_np = []
            for k in keypoints:
                if k is None:
                    kpts_np.append([0.0, 0.0, 0.0])
                    continue
                px    = float(k.get("x", 0))
                py    = float(k.get("y", 0))
                pconf = float(k.get("conf", 0))
                # Normalize: edge sends conf as 0-100, engine expects 0-1
                if pconf > 1.0:
                    pconf /= 100.0
                kpts_np.append([px, py, pconf])
            parsed_kpts = np.array(kpts_np)  # shape (17, 3)

            # Feed rolling buffer
            kpts_buffer.append(parsed_kpts)
            if len(kpts_buffer) > buffer_size:
                kpts_buffer.pop(0)

            # Fire engine every 15 frames once buffer is full
            if len(kpts_buffer) == buffer_size and frame_count % 15 == 0:
                score, feedback, devs = score_sequence(kpts_buffer, current_class)
                print(f"[{current_class}] Score: {score:.1f} | Devs: {[f'{d:.2f}' for d in devs]}")

        # --- Render HUD ---
        draw_visuals(frame, score, feedback, devs, parsed_kpts, current_class, fps=fps, force_error=force_err)

        display = cv2.resize(frame, (960, 960)) if h_frame < 960 else frame
        cv2.imshow("Red Spot Action Analysis PRO — Live UDP", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('t'):
            force_err = not force_err
            print(f"Force-error highlight: {force_err}")

    except KeyboardInterrupt:
        break
    except Exception as e:
        print(f"Error: {e}")
        continue

sock.close()
cv2.destroyAllWindows()