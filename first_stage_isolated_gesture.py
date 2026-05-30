import argparse
import csv
import pickle
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_TASK_MODEL = ROOT / "models" / "hand_landmarker.task"
DEFAULT_DATASET = ROOT / "data" / "isolated_gesture_samples.csv"
DEFAULT_MODEL = ROOT / "models" / "isolated_gesture_classifier.pkl"

NUM_HANDS = 2
NUM_LANDMARKS = 21
COORDS = 3
FEATURE_SIZE = NUM_HANDS + NUM_HANDS * NUM_LANDMARKS * COORDS
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def create_landmarker(model_path: Path, num_hands: int = NUM_HANDS):
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    model_buffer = model_path.read_bytes()

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_buffer),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return HandLandmarker.create_from_options(options)


def detect_frame(landmarker, frame, timestamp_ms: int):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(image, timestamp_ms)


def handedness_name(result, index: int) -> str:
    if not result.handedness or index >= len(result.handedness):
        return ""
    if not result.handedness[index]:
        return ""
    return result.handedness[index][0].category_name or ""


def normalize_landmarks(hand_landmarks):
    points = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    wrist = points[0].copy()
    points -= wrist
    scale = float(np.max(np.linalg.norm(points[:, :2], axis=1)))
    if scale < 1e-6:
        scale = 1.0
    points /= scale
    return points.reshape(-1)


def extract_feature(result):
    slots = [None, None]
    if result.hand_landmarks:
        pending = []
        for index, hand in enumerate(result.hand_landmarks):
            name = handedness_name(result, index).lower()
            feature = normalize_landmarks(hand)
            if name == "left" and slots[0] is None:
                slots[0] = feature
            elif name == "right" and slots[1] is None:
                slots[1] = feature
            else:
                x_mean = float(np.mean([lm.x for lm in hand]))
                pending.append((x_mean, feature))

        for _, feature in sorted(pending, key=lambda item: item[0]):
            for slot_index in range(NUM_HANDS):
                if slots[slot_index] is None:
                    slots[slot_index] = feature
                    break

    presence = []
    features = []
    for slot in slots:
        if slot is None:
            presence.append(0.0)
            features.extend([0.0] * (NUM_LANDMARKS * COORDS))
        else:
            presence.append(1.0)
            features.extend(slot.tolist())
    return np.array(presence + features, dtype=np.float32)


def feature_header():
    names = ["label", "created_at"]
    names.extend(f"feature_{i:03d}" for i in range(FEATURE_SIZE))
    return names


def append_sample(dataset_path: Path, label: str, feature):
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    exists = dataset_path.exists()
    with dataset_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not exists:
            writer.writerow(feature_header())
        writer.writerow([label, int(time.time() * 1000), *feature.tolist()])


def load_dataset(dataset_path: Path):
    labels = []
    rows = []
    with dataset_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            labels.append(row["label"])
            rows.append([float(row[f"feature_{i:03d}"]) for i in range(FEATURE_SIZE)])
    if not rows:
        raise RuntimeError(f"No samples found in {dataset_path}")
    return np.array(rows, dtype=np.float32), np.array(labels)


def draw_result(frame, result):
    if not result.hand_landmarks:
        return frame

    height, width = frame.shape[:2]
    for hand in result.hand_landmarks:
        points = [(int(lm.x * width), int(lm.y * height)) for lm in hand]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 200, 255), 2)
        for x, y in points:
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
    return frame


def open_camera(camera_id: int):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_id}")
    return cap


def collect(args):
    if not args.label.strip():
        raise RuntimeError("Label cannot be empty.")
    if not args.model.exists():
        raise RuntimeError(f"Hand landmarker model not found: {args.model}")

    cap = open_camera(args.camera)
    saved = 0
    start = time.time()

    with create_landmarker(args.model) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_ms = int((time.time() - start) * 1000)
            result = detect_frame(landmarker, frame, timestamp_ms)
            frame = draw_result(frame, result)

            elapsed = time.time() - start
            if result.hand_landmarks and elapsed >= args.warmup:
                append_sample(args.dataset, args.label, extract_feature(result))
                saved += 1

            cv2.putText(frame, f"Collect: {args.label}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, f"Saved: {saved}", (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, "Press q to stop", (20, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("first-stage collect", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if args.seconds > 0 and elapsed >= args.seconds:
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} samples for label '{args.label}' to {args.dataset}")


def build_classifier(name: str):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True))
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=42),
        )
    return RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced")


def train(args):
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split

    x, y = load_dataset(args.dataset)
    label_counts = Counter(y)
    if len(label_counts) < 2:
        raise RuntimeError("At least two labels are required for training.")

    min_count = min(label_counts.values())
    stratify = y if min_count >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=stratify,
    )

    clf = build_classifier(args.classifier)
    clf.fit(x_train, y_train)

    predictions = clf.predict(x_test)
    print("Label counts:")
    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=sorted(label_counts)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        pickle.dump({"classifier": clf, "labels": sorted(label_counts)}, file)
    print(f"\nSaved classifier to {args.output}")


def load_classifier(model_path: Path):
    with model_path.open("rb") as file:
        payload = pickle.load(file)
    return payload["classifier"], payload.get("labels", [])


def predict(args):
    if not args.hand_model.exists():
        raise RuntimeError(f"Hand landmarker model not found: {args.hand_model}")
    if not args.classifier.exists():
        raise RuntimeError(f"Classifier not found: {args.classifier}")

    clf, _ = load_classifier(args.classifier)
    cap = open_camera(args.camera)
    votes = deque(maxlen=args.smooth)
    stable_label = ""
    start = time.time()

    with create_landmarker(args.hand_model) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            timestamp_ms = int((time.time() - start) * 1000)
            result = detect_frame(landmarker, frame, timestamp_ms)
            frame = draw_result(frame, result)

            current = ""
            confidence_text = ""
            if result.hand_landmarks:
                feature = extract_feature(result).reshape(1, -1)
                current = str(clf.predict(feature)[0])
                votes.append(current)

                if hasattr(clf, "predict_proba"):
                    prob = float(np.max(clf.predict_proba(feature)))
                    confidence_text = f" conf={prob:.2f}"

            if votes:
                label, count = Counter(votes).most_common(1)[0]
                if count >= max(1, int(args.smooth * args.threshold)):
                    stable_label = label

            cv2.putText(frame, f"Raw: {current}{confidence_text}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Stable: {stable_label}", (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press q to stop", (20, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("first-stage predict", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


def show_dataset(args):
    _, y = load_dataset(args.dataset)
    print(f"Dataset: {args.dataset}")
    for label, count in sorted(Counter(y).items()):
        print(f"  {label}: {count}")


def parse_args():
    parser = argparse.ArgumentParser(description="First stage: isolated gesture recognition.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser("collect", help="Collect labeled landmark samples from webcam.")
    collect_parser.add_argument("--label", required=True, help="Gesture label, such as 0, 1, hello, thanks.")
    collect_parser.add_argument("--seconds", type=float, default=20.0, help="Collection duration. Use 0 for manual stop.")
    collect_parser.add_argument("--warmup", type=float, default=2.0, help="Seconds to wait before saving samples.")
    collect_parser.add_argument("--camera", type=int, default=0)
    collect_parser.add_argument("--model", type=Path, default=DEFAULT_TASK_MODEL)
    collect_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    collect_parser.set_defaults(func=collect)

    train_parser = subparsers.add_parser("train", help="Train and evaluate a classifier.")
    train_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    train_parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    train_parser.add_argument("--classifier", choices=["rf", "knn", "svm", "mlp"], default="rf")
    train_parser.add_argument("--test-size", type=float, default=0.25)
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser("predict", help="Run real-time isolated gesture recognition.")
    predict_parser.add_argument("--hand-model", type=Path, default=DEFAULT_TASK_MODEL)
    predict_parser.add_argument("--classifier", type=Path, default=DEFAULT_MODEL)
    predict_parser.add_argument("--camera", type=int, default=0)
    predict_parser.add_argument("--smooth", type=int, default=8, help="Number of recent frames used for voting.")
    predict_parser.add_argument("--threshold", type=float, default=0.65, help="Voting ratio needed for stable output.")
    predict_parser.set_defaults(func=predict)

    dataset_parser = subparsers.add_parser("dataset", help="Show collected sample counts.")
    dataset_parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    dataset_parser.set_defaults(func=show_dataset)

    return parser.parse_args()


def main():
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
