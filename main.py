from ultralytics import YOLO
import cv2
import os

# ===============================
# SETTINGS
# ===============================

VIDEO_PATH = "videos/bowling.mp4"
MODEL_PATH = "models/yolov8n.pt"
OUTPUT_FOLDER = "output"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Crease line x-coordinate
CREASE_X = 500

# tolerance
TOLERANCE = 10

# cooldown to avoid duplicate saves
cooldown = 0

frame_count = 0
noball_count = 0

# ===============================
# LOAD MODEL
# ===============================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")

# ===============================
# OPEN VIDEO
# ===============================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Cannot open video")
    exit()

print("Processing video...")

# ===============================
# MAIN LOOP
# ===============================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    frame = cv2.resize(frame, (800, 600))

    result_text = "LEGAL BALL"

    if cooldown > 0:
        cooldown -= 1

    # -------------------------
    # Run YOLO
    # -------------------------
    results = model(frame)

    boxes = results[0].boxes

    largest_area = 0
    bowler_box = None

    # -------------------------
    # Find largest person
    # -------------------------
    for box in boxes:

        cls = int(box.cls[0])

        # class 0 = person
        if cls != 0:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        area = (x2 - x1) * (y2 - y1)

        if area > largest_area:
            largest_area = area
            bowler_box = (x1, y1, x2, y2)

    # -------------------------
    # Draw bowler
    # -------------------------
    if bowler_box is not None:

        x1, y1, x2, y2 = bowler_box

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # approximate foot location
        foot_x = x2
        foot_y = y2

        cv2.circle(
            frame,
            (foot_x, foot_y),
            8,
            (0, 0, 255),
            -1
        )

        distance = foot_x - CREASE_X

        cv2.putText(
            frame,
            f"Distance: {distance}",
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # -------------------------
        # NO BALL
        # -------------------------
        if foot_x > CREASE_X + TOLERANCE:

            result_text = "NO BALL"

            if cooldown == 0:

                noball_count += 1

                filename = os.path.join(
                    OUTPUT_FOLDER,
                    f"noball_{noball_count}.jpg"
                )

                cv2.imwrite(filename, frame)

                cooldown = 30

        # show foot x
        cv2.putText(
            frame,
            f"Foot X : {foot_x}",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    # -------------------------
    # Draw crease line
    # -------------------------
    cv2.line(
        frame,
        (CREASE_X, 0),
        (CREASE_X, 600),
        (255, 0, 0),
        3
    )

    # -------------------------
    # Display text
    # -------------------------
    color = (0,255,0)

    if result_text == "NO BALL":
        color = (0,0,255)

    cv2.putText(
        frame,
        result_text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Frame : {frame_count}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        f"No Balls : {noball_count}",
        (20,130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    cv2.imshow("Cricket No Ball Detection", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

# ===============================
# CLEANUP
# ===============================

cap.release()
cv2.destroyAllWindows()

print("\nProcessing Completed")
print("Frames Processed :", frame_count)
print("No Balls Found :", noball_count)