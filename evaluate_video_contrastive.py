from pathlib import Path
import csv

import numpy as np
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from self_supervised_model import FrameEncoder


SPLIT_FILE = Path("outputs/controlled_split.csv")

RANDOM_CHECKPOINT = None

ORIGINAL_CHECKPOINT = Path(
    "checkpoints/self_supervised_encoder.pth"
)

VIDEO_CHECKPOINT = Path(
    "checkpoints/self_supervised_encoder_v2.pth"
)

FEATURE_CACHE = Path("outputs/video_contrastive_features.npz")

RESULT_FILE = Path(
    "outputs/video_contrastive_evaluation.txt"
)

DEVICE = torch.device("cpu")
SEED = 42


def load_split():
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Saved split not found: {SPLIT_FILE}"
        )

    with SPLIT_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        records = list(csv.DictReader(file))

    for record in records:
        record["label"] = int(record["label"])

        if record["split"] not in ("train", "test"):
            raise ValueError(
                f"Invalid split value: {record['split']}"
            )

        if not Path(record["path"]).exists():
            raise FileNotFoundError(
                f"Video missing: {record['path']}"
            )

    return records


def extract_features(records, checkpoint_path, description):
    import cv2

    if checkpoint_path is not None and not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    torch.manual_seed(SEED)

    model = FrameEncoder().to(DEVICE)

    if checkpoint_path is not None:
        state = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state)

    model.eval()

    all_features = []

    for index, record in enumerate(records):
        capture = cv2.VideoCapture(record["path"])

        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open video: {record['path']}"
            )

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if frame_count <= 0:
            capture.release()
            raise RuntimeError(
                f"No frames in video: {record['path']}"
            )

        positions = np.linspace(
            0, frame_count - 1, 8, dtype=int
        )

        frames = []

        for position in positions:
            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(position)
            )

            success, frame = capture.read()

            if not success:
                capture.release()
                raise RuntimeError(
                    f"Failed to read: {record['path']}"
                )

            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(frame, (112, 112))

            frame = frame.astype(np.float32) / 255.0

            frames.append(
                torch.from_numpy(frame).permute(2, 0, 1)
            )

        capture.release()

        video = torch.stack(frames).to(DEVICE)

        with torch.no_grad():
            features, _ = model(video)

        # Average the same 8 frame-level features for all models.
        video_features = features.mean(dim=0)

        all_features.append(
            video_features.cpu().numpy()
        )

        if (index + 1) % 25 == 0 or index + 1 == len(records):
            print(
                f"{description}: {index + 1}/{len(records)} videos"
            )

    return np.asarray(all_features, dtype=np.float32)


def evaluate(features, train_indices, test_indices, labels):
    scaler = StandardScaler()

    train_features = scaler.fit_transform(
        features[train_indices]
    )

    test_features = scaler.transform(
        features[test_indices]
    )

    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    )

    classifier.fit(train_features, labels[train_indices])

    predictions = classifier.predict(test_features)

    return (
        accuracy_score(labels[test_indices], predictions),
        f1_score(
            labels[test_indices],
            predictions,
            average="macro",
            zero_division=0
        )
    )


def main():
    records = load_split()

    labels = np.asarray(
        [record["label"] for record in records],
        dtype=np.int64
    )

    train_indices = np.asarray([
        i for i, record in enumerate(records)
        if record["split"] == "train"
    ])

    test_indices = np.asarray([
        i for i, record in enumerate(records)
        if record["split"] == "test"
    ])

    print("Fixed evaluation videos:", len(records))
    print("Training videos:", len(train_indices))
    print("Testing videos:", len(test_indices))

    if FEATURE_CACHE.exists():
        print(
            "Feature cache found. Loading cached features."
        )

        cached = np.load(FEATURE_CACHE)

        random_features = cached["random"]
        original_features = cached["original"]
        video_features = cached["video_level"]

    else:
        print("\nExtracting random CNN features...")

        random_features = extract_features(
            records,
            None,
            "Random CNN"
        )

        print("\nExtracting original CNN features...")

        original_features = extract_features(
            records,
            ORIGINAL_CHECKPOINT,
            "Original CNN"
        )

        print("\nExtracting video-level CNN features...")

        video_features = extract_features(
            records,
            VIDEO_CHECKPOINT,
            "Video-level CNN"
        )

        np.savez_compressed(
            FEATURE_CACHE,
            random=random_features,
            original=original_features,
            video_level=video_features
        )

        print("Feature cache saved:", FEATURE_CACHE)

    results = {}

    results["Random CNN"] = evaluate(
        random_features,
        train_indices,
        test_indices,
        labels
    )

    results["Original self-supervised CNN"] = evaluate(
        original_features,
        train_indices,
        test_indices,
        labels
    )

    results["Video-level contrastive CNN"] = evaluate(
        video_features,
        train_indices,
        test_indices,
        labels
    )

    lines = [
        "VIDEO-LEVEL CONTRASTIVE EVALUATION",
        f"Videos: {len(records)}",
        f"Training videos: {len(train_indices)}",
        f"Testing videos: {len(test_indices)}",
        f"Classes: {len(np.unique(labels))}",
        "All models use the same saved train/test split.",
        ""
    ]

    for name, (accuracy, macro_f1) in results.items():
        lines.extend([
            name,
            f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)",
            f"Macro F1: {macro_f1:.4f}",
            ""
        ])

    report = "\n".join(lines)

    print("\n" + report)

    RESULT_FILE.write_text(report, encoding="utf-8")

    print("Results saved to:", RESULT_FILE)


if __name__ == "__main__":
    main()
