from pathlib import Path
import csv

import cv2
import numpy as np
import torch

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from self_supervised_model import FrameEncoder


SPLIT_FILE = Path("outputs/controlled_split.csv")

ORIGINAL_CHECKPOINT = Path(
    "checkpoints/self_supervised_encoder.pth"
)

VIDEO_CHECKPOINT = Path(
    "checkpoints/self_supervised_encoder_v2.pth"
)

RESULT_FILE = Path(
    "outputs/aligned_contrastive_evaluation.txt"
)

FEATURE_CACHE = Path(
    "outputs/aligned_contrastive_features.npz"
)

NUM_FRAMES = 4
IMAGE_SIZE = 112
SEED = 42
DEVICE = torch.device("cpu")


def load_split():
    with SPLIT_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        records = list(csv.DictReader(file))

    for record in records:
        record["label"] = int(record["label"])

        if record["split"] not in ("train", "test"):
            raise ValueError(
                f"Invalid split: {record['split']}"
            )

        if not Path(record["path"]).exists():
            raise FileNotFoundError(
                f"Video not found: {record['path']}"
            )

    return records


def extract_features(records, checkpoint_path, description):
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
                f"No readable frames: {record['path']}"
            )

        positions = np.linspace(
            0,
            frame_count - 1,
            NUM_FRAMES,
            dtype=int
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
                    f"Frame read failed: {record['path']}"
                )

            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame, (IMAGE_SIZE, IMAGE_SIZE)
            )

            frame = frame.astype(np.float32) / 255.0

            frames.append(
                torch.from_numpy(frame).permute(2, 0, 1)
            )

        capture.release()

        video = torch.stack(frames).to(DEVICE)

        with torch.no_grad():
            _, embeddings = model(video)

        # Match training: average the four projection embeddings.
        video_embedding = embeddings.mean(dim=0)

        all_features.append(
            video_embedding.cpu().numpy()
        )

        if (index + 1) % 25 == 0 or index + 1 == len(records):
            print(
                f"{description}: "
                f"{index + 1}/{len(records)} videos"
            )

    return np.asarray(all_features, dtype=np.float32)


def evaluate(features, train_indices, test_indices, labels):
    scaler = StandardScaler()

    x_train = scaler.fit_transform(
        features[train_indices]
    )

    x_test = scaler.transform(
        features[test_indices]
    )

    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    )

    classifier.fit(x_train, labels[train_indices])
    predictions = classifier.predict(x_test)

    accuracy = accuracy_score(
        labels[test_indices], predictions
    )

    macro_f1 = f1_score(
        labels[test_indices],
        predictions,
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1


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

    print("Aligned contrastive evaluation")
    print("Videos:", len(records))
    print("Training videos:", len(train_indices))
    print("Testing videos:", len(test_indices))
    print("Frames per video:", NUM_FRAMES)
    print("Representation: mean of projection embeddings")
    print("All models use the same saved split.")

    if FEATURE_CACHE.exists():
        print("\nLoading aligned feature cache...")
        cached = np.load(FEATURE_CACHE)

        random_features = cached["random"]
        original_features = cached["original"]
        video_features = cached["video_level"]

    else:
        print("\nExtracting random CNN embeddings...")
        random_features = extract_features(
            records, None, "Random CNN"
        )

        print("\nExtracting original checkpoint embeddings...")
        original_features = extract_features(
            records, ORIGINAL_CHECKPOINT, "Original CNN"
        )

        print("\nExtracting video-level checkpoint embeddings...")
        video_features = extract_features(
            records, VIDEO_CHECKPOINT, "Video-level CNN"
        )

        np.savez_compressed(
            FEATURE_CACHE,
            random=random_features,
            original=original_features,
            video_level=video_features
        )

        print("Feature cache saved:", FEATURE_CACHE)

    results = {
        "Random CNN projection embeddings": evaluate(
            random_features, train_indices, test_indices, labels
        ),
        "Original self-supervised projection embeddings": evaluate(
            original_features, train_indices, test_indices, labels
        ),
        "Video-level contrastive projection embeddings": evaluate(
            video_features, train_indices, test_indices, labels
        )
    }

    lines = [
        "ALIGNED CONTRASTIVE EVALUATION",
        f"Videos: {len(records)}",
        f"Training videos: {len(train_indices)}",
        f"Testing videos: {len(test_indices)}",
        f"Classes: {len(np.unique(labels))}",
        f"Frames per video: {NUM_FRAMES}",
        "Representation: mean of projection embeddings",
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

    RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULT_FILE.write_text(report, encoding="utf-8")

    print("Results saved to:", RESULT_FILE)


if __name__ == "__main__":
    main()
