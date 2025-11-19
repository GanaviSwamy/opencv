import cv2
import os
import sys
import math
from collections import deque

# ------------------ LOAD FACE DETECTION ------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ------------------ LOAD OWNER IMAGE (resolve relative to script)
base_dir = os.path.dirname(os.path.abspath(__file__))
owner_path = os.path.join(base_dir, "owner", "owner.jpg")
owner_jpg = cv2.imread(owner_path)
if owner_jpg is None:
    print(f"ERROR: could not read owner image at {owner_path!r}. Place a clear owner photo at that path.")
    sys.exit(1)

owner_gray = cv2.cvtColor(owner_jpg, cv2.COLOR_BGR2GRAY)

# ------------------ ORB FEATURE EXTRACTOR ------------------
# increase features to get more keypoints for faces
orb = cv2.ORB_create(nfeatures=2000)
kp_owner, des_owner = orb.detectAndCompute(owner_gray, None)
if des_owner is None or len(kp_owner) == 0:
    print(f"ERROR: could not compute ORB descriptors for owner image ({owner_path}). Use a clear frontal face photo.")
    sys.exit(1)

# Use knn matching + Lowe's ratio test (more robust than crossCheck=True)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

# ------------------ START REAL-TIME CAMERA ------------------
video = cv2.VideoCapture(0)

# Simple per-face temporal smoothing / tracking
tracked_faces = {}  # id -> {center, history:deque, last_seen}
next_track_id = 0
frame_counter = 0

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def majority_label(history):
    if not history:
        return None
    cnt = {}
    for l in history:
        cnt[l] = cnt.get(l, 0) + 1
    return max(cnt.items(), key=lambda x: x[1])[0]

def iou(rect1, rect2):
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1+w1, x2+w2)
    yb = min(y1+h1, y2+h2)
    inter_w = max(0, xb-xa)
    inter_h = max(0, yb-ya)
    inter = inter_w * inter_h
    area1 = w1*h1
    area2 = w2*h2
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def is_owner_match(kp_owner, kp_face, good_matches, min_good=24, ratio_threshold=0.25):
    """Decide if face belongs to owner based on absolute good matches and ratio."""
    if good_matches >= min_good:
        return True
    # fallback: relative ratio of good matches to owner keypoints
    if kp_owner > 0 and (good_matches / kp_owner) >= ratio_threshold:
        return True
    return False

def nms(boxes, thresh=0.3):
    """Non-maximum suppression on boxes list of (x,y,w,h). Keeps largest boxes."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda r: r[2]*r[3], reverse=True)
    keep = []
    for b in boxes:
        if all(iou(b, k) < thresh for k in keep):
            keep.append(b)
    return keep

while True:
    ret, frame = video.read()
    if not ret:
        print("ERROR: failed to read from camera.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # suppress overlapping detections using NMS
    selected = nms(list(faces), thresh=0.3)

    for (x, y, w, h) in selected:
        face_region = gray[y:y+h, x:x+w]

        # normalize face size to improve descriptor consistency
        try:
            face_resized = cv2.resize(face_region, (300, 300))
        except Exception:
            face_resized = face_region

        kp_face, des_face = orb.detectAndCompute(face_resized, None)

        label = "No Face"
        color = (255, 0, 0)

        # compute center for tracking
        cx = x + w//2
        cy = y + h//2

        # match to existing track using IoU or small center distance
        matched_id = None
        for tid, t in list(tracked_faces.items()):
            if iou((x, y, w, h), t.get('rect', (0,0,0,0))) > 0.3 or dist((cx, cy), t['center']) < 30:
                matched_id = tid
                break

        if matched_id is None:
            tracked_faces[next_track_id] = {'center': (cx, cy), 'rect': (x, y, w, h), 'history': deque(maxlen=9), 'last_seen': frame_counter, 'last_label': None}
            matched_id = next_track_id
            next_track_id += 1

        # update center, rect and last_seen
        tracked_faces[matched_id]['center'] = (cx, cy)
        tracked_faces[matched_id]['rect'] = (x, y, w, h)
        tracked_faces[matched_id]['last_seen'] = frame_counter

        if des_face is not None and des_owner is not None:
            # knn match and ratio test
            matches = bf.knnMatch(des_owner, des_face, k=2)
            good = []
            for m_n in matches:
                if len(m_n) != 2:
                    continue
                m, n = m_n
                if m.distance < 0.7 * n.distance:
                    good.append(m)

            good_count = len(good)
            kp_owner_count = len(kp_owner)
            kp_face_count = len(kp_face) if kp_face is not None else 0
            ratio = good_count / kp_owner_count if kp_owner_count > 0 else 0

            # compute metrics
            current_label = None
            if is_owner_match(kp_owner_count, kp_face_count, good_count):
                current_label = "User"
            else:
                current_label = "Intruder"

            # append to track history
            tracked_faces[matched_id]['history'].append(current_label)

            # decide final label only if stable: require at least 3 'User' votes to show 'User'
            hist = tracked_faces[matched_id]['history']
            maj = majority_label(hist)
            user_votes = hist.count('User')
            if maj == 'User' and user_votes >= 5:
                label = 'User'
                color = (0, 255, 0)
            elif maj == 'Intruder':
                label = 'Intruder'
                color = (0, 0, 255)
            else:
                label = 'Checking'
                color = (0, 255, 255)

            # print only when label changes for a track
            if tracked_faces[matched_id].get('last_label') != label:
                print(f"Track {matched_id} label -> {label} (good_matches={good_count}, kp_face={kp_face_count})")
                tracked_faces[matched_id]['last_label'] = label

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # cleanup old tracks
    for tid, t in list(tracked_faces.items()):
        if frame_counter - t['last_seen'] > 30:
            del tracked_faces[tid]

    cv2.imshow("Authentication System", frame)

    if cv2.waitKey(1) == ord('q'):
        break
    frame_counter += 1

video.release()
cv2.destroyAllWindows()