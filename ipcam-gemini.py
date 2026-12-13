from datetime import datetime
import os
import threading
import time
import cv2
from ultralytics import YOLO

# --- CONFIGURATION ---
RTSP_URL = "rtsp://admin:desi159753@192.168.5.64:554/h264Preview_01_main"
CAM_NAME = "Cam_01"
BASE_FRAMES_DIR = "Frames"

# Capture Settings
MAX_SHOTS_PER_PERSON = 2  # Strictly 2 shots per pass
SHOT_INTERVAL_SEC = 1.0  # 1 second between 1st and 2nd shot
MOTION_THRESHOLD = 1500
AWAKE_HOLD_SEC = 6.0  # Stay awake longer so tracker doesn't lose ID mid-walk
PASS_COOLDOWN_SEC = 10.0  # Ignore same area for 10s after 2 shots are taken

# Storage Management
MAX_STORAGE_MB = 500
JPEG_QUALITY = 85

os.makedirs(BASE_FRAMES_DIR, exist_ok=True)
yolo = YOLO("yolov8n.pt")


class FreshCamera:

  def __init__(self, url):
    self.url = url
    self.cap = cv2.VideoCapture(self.url)
    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    self.ret, self.frame = self.cap.read()
    self.lock = threading.Lock()
    self.running = True
    threading.Thread(target=self._update, daemon=True).start()

  def _update(self):
    while self.running:
      ret, frame = self.cap.read()
      if not ret:
        time.sleep(1)
        self.cap.release()
        self.cap = cv2.VideoCapture(self.url)
        continue
      with self.lock:
        self.ret, self.frame = ret, frame

  def read(self):
    with self.lock:
      return self.ret, self.frame.copy() if self.frame is not None else None

  def release(self):
    self.running = False
    self.cap.release()


def enforce_storage_limit(directory, max_mb):
  max_bytes = max_mb * 1024 * 1024
  files = []
  total_size = 0
  for root, _, filenames in os.walk(directory):
    for f in filenames:
      if f.endswith(".jpg"):
        fp = os.path.join(root, f)
        files.append((os.path.getmtime(fp), os.path.getsize(fp), fp))
        total_size += os.path.getsize(fp)

  if total_size > max_bytes:
    files.sort()
    for _, size, fp in files:
      os.remove(fp)
      total_size -= size
      if total_size <= max_bytes:
        break
    for root, dirs, filenames in os.walk(directory, topdown=False):
      if root != directory and not dirs and not filenames:
        os.rmdir(root)


cam = FreshCamera(RTSP_URL)
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=300, varThreshold=50, detectShadows=False
)

# {track_id: [shots_taken, last_shot_time]}
captured_people = {}
# List of (center_x, center_y, timestamp) for completed captures to block ID-reset duplicates
completed_zones = []
last_motion_time = 0

print(f"Monitoring {CAM_NAME}... Press 'q' to quit.")

while True:
  ret, frame = cam.read()
  if not ret or frame is None:
    time.sleep(0.1)
    continue

  # 1. Motion Wake-Up
  small_frame = cv2.resize(frame, (320, 180))
  motion_pixels = cv2.countNonZero(bg_subtractor.apply(small_frame))
  current_time = time.time()

  if motion_pixels > MOTION_THRESHOLD:
    last_motion_time = current_time

  if (current_time - last_motion_time) >= AWAKE_HOLD_SEC:
    # Clear old completed zones when fully asleep
    completed_zones = [
        z for z in completed_zones if (current_time - z[2]) < PASS_COOLDOWN_SEC
    ]
    cv2.putText(
        frame,
        "STATUS: SLEEPING",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (150, 150, 150),
        2,
    )
    cv2.imshow(f"Live Feed - {CAM_NAME}", frame)
    if cv2.waitKey(50) & 0xFF == ord("q"):
      break
    continue

  # 2. Awake: Track with ByteTrack (better ID persistence)
  clean_frame = frame.copy()
  results = yolo.track(
      frame,
      classes=[0],
      conf=0.55,
      persist=True,
      tracker="bytetrack.yaml",
      verbose=False,
  )

  should_save_frame = False
  # Expire old zone locks
  completed_zones = [
      z for z in completed_zones if (current_time - z[2]) < PASS_COOLDOWN_SEC
  ]

  for result in results:
    if result.boxes is not None and result.boxes.id is not None:
      boxes = result.boxes.xyxy.cpu().numpy()
      track_ids = result.boxes.id.int().cpu().tolist()

      for box, track_id in zip(boxes, track_ids):
        x1, y1, x2, y2 = map(int, box)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if track_id not in captured_people:
          # Check if this "new" ID is actually the same person whose ID just reset
          is_duplicate_zone = any(
              abs(cx - zx) < 120 and abs(cy - zy) < 120
              for zx, zy, _ in completed_zones
          )
          if is_duplicate_zone:
            # Mark as already maxed out
            captured_people[track_id] = [MAX_SHOTS_PER_PERSON, current_time]
          else:
            captured_people[track_id] = [0, 0.0]

        shots_taken, last_shot_time = captured_people[track_id]

        if (
            shots_taken < MAX_SHOTS_PER_PERSON
            and (current_time - last_shot_time) >= SHOT_INTERVAL_SEC
        ):
          should_save_frame = True
          new_count = shots_taken + 1
          captured_people[track_id] = [new_count, current_time]

          # Once 2 shots are reached, lock this spatial zone for PASS_COOLDOWN_SEC
          if new_count >= MAX_SHOTS_PER_PERSON:
            completed_zones.append((cx, cy, current_time))

        color = (
            (0, 255, 0)
            if captured_people[track_id][0] < MAX_SHOTS_PER_PERSON
            else (255, 165, 0)
        )
        label = (
            f"ID:{track_id}"
            f" ({captured_people[track_id][0]}/{MAX_SHOTS_PER_PERSON})"
        )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

  # 3. Save & Manage Storage
  now = datetime.now()
  overlay_text = f"{CAM_NAME} | {now.strftime('%Y-%m-%d %H:%M:%S')}"
  cv2.putText(
      frame,
      f"AWAKE | {overlay_text}",
      (15, 35),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
      (0, 255, 255),
      2,
  )

  if should_save_frame:
    date_folder = os.path.join(BASE_FRAMES_DIR, now.strftime("%Y-%m-%d"))
    os.makedirs(date_folder, exist_ok=True)
    cv2.putText(
        clean_frame,
        overlay_text,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    filename = f"{CAM_NAME}_{now.strftime('%H-%M-%S_%f')[:-4]}.jpg"
    filepath = os.path.join(date_folder, filename)
    cv2.imwrite(
        filepath, clean_frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    print(f"[CAPTURED] {filepath}")
    enforce_storage_limit(BASE_FRAMES_DIR, MAX_STORAGE_MB)

  cv2.imshow(f"Live Feed - {CAM_NAME}", frame)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cam.release()
cv2.destroyAllWindows()
