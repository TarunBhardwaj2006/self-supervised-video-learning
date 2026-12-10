from pathlib import Path
import csv

import cv2
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from temporal_model import TemporalVideoEncoder
from self_supervised_model import FrameEncoder


# ---------------- CONFIGURATION ----------------

DATASET_ROOT = Path(r"C:\Users\Admin\Downloads\UCF101\UCF-101")
CHECKPOINT_PATH = Path("checkpoints/self_supervised_encoder.pth")
PRETRAIN_PATHS = Path("outputs/pretraining_video_paths.txt")

OUTPUT_DIR = Path("outputs")
SPLIT_FILE = OUTPUT_DIR / "controlled_split.csv"
RESULT_FILE = OUTPUT_DIR / "controlled_experiment_results.txt"

NUM_CLASSES = 20
VIDEOS_PER_CLASS = 15
NUM_FRAMES = 8
IMAGE_SIZE = 112
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001
SEED = 42
DEVICE = torch.device("cpu")
# ---------------- REPRODUCIBILITY ----------------
torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------- VIDEO SELECTION ----------------

def build_video_list():
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_ROOT}"
        )

    if not PRETRAIN_PATHS.exists():
        raise FileNotFoundError(
            f"Missing pretraining list: {PRETRAIN_PATHS}"
        )

    pretrained_paths = {
        str(Path(line.strip()).resolve()).lower()
        for line in PRETRAIN_PATHS.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    }

    class_dirs = sorted(
        folder for folder in DATASET_ROOT.iterdir()
        if folder.is_dir()
    )

    if len(class_dirs) < NUM_CLASSES:
        raise RuntimeError("Not enough class folders.")

    selected_indices = np.linspace(
        0,
        len(class_dirs) - 1,
        NUM_CLASSES,
        dtype=int
    )

    records = []

    for label, class_index in enumerate(selected_indices):
        class_dir = class_dirs[class_index]

        candidates = sorted(
            path for path in class_dir.iterdir()
            if path.suffix.lower() == ".avi"
        )

        if not candidates:
            continue

        positions = np.linspace(
            0,
            len(candidates) - 1,
            min(VIDEOS_PER_CLASS, len(candidates)),
            dtype=int
        )

        for position in positions:
            path = candidates[position]

            if str(path.resolve()).lower() in pretrained_paths:
                continue

            records.append({
                "path": str(path.resolve()),
                "label": label,
                "class_name": class_dir.name
            })

    return records


# ---------------- FIXED TRAIN/TEST SPLIT ----------------

def load_or_create_split():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if SPLIT_FILE.exists():
        print("Loading existing train/test split...")

        with SPLIT_FILE.open(
            "r", newline="", encoding="utf-8"
        ) as file:
            records = list(csv.DictReader(file))

        for record in records:
            if not Path(record["path"]).exists():
                raise FileNotFoundError(
                    "A video from the saved split is missing: "
                    + record["path"]
                )

            record["label"] = int(record["label"])

        return records

    print("Creating a new stratified train/test split...")

    records = build_video_list()

    # Keep only classes with at least 3 eligible videos.
    counts = {}

    for record in records:
        counts[record["label"]] = (
            counts.get(record["label"], 0) + 1
        )

    records = [
        record for record in records
        if counts[record["label"]] >= 3
    ]

    if len(set(record["label"] for record in records)) < 2:
        raise RuntimeError("Not enough classes for evaluation.")

    indices = np.arange(len(records))
    labels = np.array(
        [record["label"] for record in records]
    )

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    train_set = set(train_indices.tolist())
    test_set = set(test_indices.tolist())

    for index, record in enumerate(records):
        record["split"] = (
            "train" if index in train_set else "test"
        )

    # Save exact paths, labels, and split assignments.
    with SPLIT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["path", "label", "class_name", "split"]
        )
        writer.writeheader()
        writer.writerows(records)

    print("Saved fixed split:", SPLIT_FILE)

    return records


# ---------------- FRAME EXTRACTION ----------------

def load_video_frames(path):
    capture = cv2.VideoCapture(path)

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Video has no frames: {path}")

    positions = np.linspace(
        0, frame_count - 1, NUM_FRAMES, dtype=int
    )

    frames = []

    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        success, frame = capture.read()

        if not success:
            capture.release()
            raise RuntimeError(
                f"Failed to read frame from: {path}"
            )

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(
            frame, (IMAGE_SIZE, IMAGE_SIZE)
        )

        frame = frame.astype(np.float32) / 255.0

        frames.append(
            torch.from_numpy(frame).permute(2, 0, 1)
        )

    capture.release()

    return torch.stack(frames)


# ---------------- CNN FEATURE EXTRACTION ----------------

def extract_sequence_features(encoder, records, description):
    encoder.eval()
    sequences = []

    for index, record in enumerate(records):
        frames = load_video_frames(record["path"])

        with torch.no_grad():
            features, _ = encoder(frames.to(DEVICE))

        sequences.append(features.cpu().numpy())

        if (index + 1) % 25 == 0 or index + 1 == len(records):
            print(
                f"{description}: {index + 1}/{len(records)} videos"
            )

    return np.asarray(sequences, dtype=np.float32)


# ---------------- CLASSIFICATION METRICS ----------------

def evaluate_logistic_regression(
    train_features, train_labels,
    test_features, test_labels
):
    scaler = StandardScaler()

    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)

    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=SEED
    )

    classifier.fit(train_features, train_labels)
    predictions = classifier.predict(test_features)

    return (
        accuracy_score(test_labels, predictions),
        f1_score(
            test_labels, predictions,
            average="macro",
            zero_division=0
        )
    )


# ---------------- TRAIN TEMPORAL CLASSIFIER ----------------

def train_gru_classifier(
    sequences, labels, train_indices, test_indices
):
    # CNN features are frozen; train the GRU and classifier head.
    torch.manual_seed(SEED)

    model = TemporalVideoEncoder().to(DEVICE)

    for parameter in model.frame_encoder.parameters():
        parameter.requires_grad = False

    model.frame_encoder.eval()

    classes = np.unique(labels)
    class_to_index = {
        int(label): index
        for index, label in enumerate(classes)
    }

    encoded_labels = np.array([
        class_to_index[int(label)]
        for label in labels
    ])

    # Train on the precomputed sequence features.
    train_x = torch.tensor(
        sequences[train_indices], dtype=torch.float32
    )
    train_y = torch.tensor(
        encoded_labels[train_indices], dtype=torch.long
    )

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    classifier = nn.Linear(
        128, len(classes)
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        list(model.temporal_encoder.parameters())
        + list(model.video_projection.parameters())
        + list(classifier.parameters()),
        lr=LEARNING_RATE
    )

    loss_function = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        model.frame_encoder.eval()

        total_loss = 0.0
        total_examples = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            temporal_output, _ = model.temporal_encoder(
                batch_x
            )

            embedding = model.video_projection(
                temporal_output[:, -1, :]
            )

            logits = classifier(embedding)
            loss = loss_function(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_y)
            total_examples += len(batch_y)

        print(
            f"GRU epoch {epoch + 1}/{EPOCHS} | "
            f"loss: {total_loss / total_examples:.4f}"
        )

    # Evaluate the trained classification head on held-out videos.
    model.eval()
    classifier.eval()

    test_x = torch.tensor(
        sequences[test_indices], dtype=torch.float32
    )

    with torch.no_grad():
        temporal_output, _ = model.temporal_encoder(test_x)

        embedding = model.video_projection(
            temporal_output[:, -1, :]
        )

        predictions = classifier(embedding).argmax(dim=1).numpy()

    true_labels = encoded_labels[test_indices]

    accuracy = accuracy_score(true_labels, predictions)
    macro_f1 = f1_score(
        true_labels, predictions,
        average="macro",
        zero_division=0
    )

    return accuracy, macro_f1


# ---------------- MAIN EXPERIMENT ----------------

def main():
    records = load_or_create_split()

    paths = [record["path"] for record in records]
    labels = np.array(
        [record["label"] for record in records],
        dtype=np.int64
    )

    train_indices = np.array([
        index for index, record in enumerate(records)
        if record["split"] == "train"
    ])

    test_indices = np.array([
        index for index, record in enumerate(records)
        if record["split"] == "test"
    ])

    if len(set(train_indices) & set(test_indices)) != 0:
        raise RuntimeError("Train/test overlap detected.")

    if set(paths[index] for index in train_indices) & set(
        paths[index] for index in test_indices
    ):
        raise RuntimeError("A video appears in both splits.")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nControlled experiment")
    print("Total videos:", len(records))
    print("Training videos:", len(train_indices))
    print("Testing videos:", len(test_indices))
    print("Classes:", len(np.unique(labels)))
    print("Train/test video overlap: 0")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # The saved checkpoint belongs to the original frame encoder.
    trained_encoder = FrameEncoder().to(DEVICE)
    trained_encoder.load_state_dict(checkpoint)
    trained_encoder.eval()

    # Reproducible random encoder baseline.
    torch.manual_seed(12345)
    random_encoder = FrameEncoder().to(DEVICE)
    random_encoder.eval()

    # Extract both representations for exactly the same videos.
    random_sequences = extract_sequence_features(
        random_encoder, records, "Random CNN"
    )

    trained_sequences = extract_sequence_features(
        trained_encoder, records, "Self-supervised CNN"
    )

    # CNN-only baselines: average the same 8 frame features.
    random_video_features = random_sequences.mean(axis=1)
    trained_video_features = trained_sequences.mean(axis=1)

    random_accuracy, random_f1 = evaluate_logistic_regression(
        random_video_features[train_indices],
        labels[train_indices],
        random_video_features[test_indices],
        labels[test_indices]
    )

    trained_accuracy, trained_f1 = evaluate_logistic_regression(
        trained_video_features[train_indices],
        labels[train_indices],
        trained_video_features[test_indices],
        labels[test_indices]
    )

    print("\nTraining the supervised GRU classifier...")
    gru_accuracy, gru_f1 = train_gru_classifier(
        trained_sequences,
        labels,
        train_indices,
        test_indices
    )

    report = (
        "\nCONTROLLED EXPERIMENT RESULTS\n"
        f"Videos: {len(records)}\n"
        f"Classes: {len(np.unique(labels))}\n"
        f"Training videos: {len(train_indices)}\n"
        f"Testing videos: {len(test_indices)}\n"
        "Train/test video overlap: 0\n\n"
        "Random CNN + Logistic Regression\n"
        f"Accuracy: {random_accuracy:.4f}\n"
        f"Macro F1: {random_f1:.4f}\n\n"
        "Self-Supervised CNN + Logistic Regression\n"
        f"Accuracy: {trained_accuracy:.4f}\n"
        f"Macro F1: {trained_f1:.4f}\n\n"
        "Self-Supervised CNN + Trained GRU Classifier\n"
        f"Accuracy: {gru_accuracy:.4f}\n"
        f"Macro F1: {gru_f1:.4f}\n\n"
        "Note: The GRU uses supervised labels for training.\n"
        "This is a preliminary 20-class subset experiment.\n"
    )

    print(report)

    RESULT_FILE.write_text(report, encoding="utf-8")

    print("Saved results to:", RESULT_FILE)
    print("Saved split to:", SPLIT_FILE)


if __name__ == "__main__":
    main()
