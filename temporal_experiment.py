from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from temporal_model import TemporalVideoEncoder
from video_dataset import UCF101Dataset


DATASET_ROOT = Path(r"C:\Users\Admin\Downloads\UCF101\UCF-101")
PRETRAIN_PATHS = Path("outputs/pretraining_video_paths.txt")
CHECKPOINT_PATH = Path("checkpoints/self_supervised_encoder.pth")

NUM_CLASSES = 20
VIDEOS_PER_CLASS = 15
BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 0.001
SEED = 42

DEVICE = torch.device("cpu")


def select_videos():
    """Select videos from 20 classes, excluding pretraining videos."""

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_ROOT}"
        )

    if not PRETRAIN_PATHS.exists():
        raise FileNotFoundError(
            f"Pretraining path list not found: {PRETRAIN_PATHS}"
        )

    pretrained = {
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
        raise RuntimeError("Not enough class folders found.")

    class_indices = np.linspace(
        0, len(class_dirs) - 1, NUM_CLASSES, dtype=int
    )

    videos = []
    labels = []

    for label, index in enumerate(class_indices):
        class_dir = class_dirs[index]

        candidates = sorted(
            file for file in class_dir.iterdir()
            if file.suffix.lower() == ".avi"
        )

        if not candidates:
            continue

        positions = np.linspace(
            0,
            len(candidates) - 1,
            min(VIDEOS_PER_CLASS, len(candidates)),
            dtype=int
        )

        selected = [candidates[position] for position in positions]

        for video_path in selected:
            resolved = str(video_path.resolve()).lower()

            if resolved in pretrained:
                continue

            videos.append(video_path)
            labels.append(label)

    return videos, np.asarray(labels, dtype=np.int64), [
        class_dirs[index].name for index in class_indices
    ]


class VideoSequenceDataset(Dataset):
    """Load one video as a sequence of 8 RGB frames."""

    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import cv2

        path = str(self.paths[index])

        capture = cv2.VideoCapture(path)

        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count <= 0:
            capture.release()
            raise RuntimeError(f"Video has no readable frames: {path}")

        positions = np.linspace(0, frame_count - 1, 8, dtype=int)

        frames = []

        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
            success, frame = capture.read()

            if not success:
                capture.release()
                raise RuntimeError(
                    f"Could not read frame {position} from {path}"
                )

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (112, 112))

            frame = frame.astype(np.float32) / 255.0
            frame = torch.from_numpy(frame).permute(2, 0, 1)

            frames.append(frame)

        capture.release()

        video = torch.stack(frames)

        return video, int(self.labels[index])


def extract_features(model, loader):
    """Extract frozen CNN frame features and temporal video features."""

    cnn_features = []
    temporal_features = []
    targets = []

    model.eval()

    with torch.no_grad():
        for videos, labels in loader:
            videos = videos.to(DEVICE)

            batch_size, num_frames, channels, height, width = (
                videos.shape
            )

            frames = videos.reshape(
                batch_size * num_frames,
                channels,
                height,
                width
            )

            frame_features, _ = model.frame_encoder(frames)

            frame_features = frame_features.reshape(
                batch_size, num_frames, -1
            )

            # CNN-only representation: average the frame features.
            pooled = frame_features.mean(dim=1)

            # CNN + GRU representation: use temporal sequence order.
            temporal_output, _ = model.temporal_encoder(
                frame_features
            )

            last_step = temporal_output[:, -1, :]
            temporal = model.video_projection(last_step)

            cnn_features.append(pooled.cpu().numpy())
            temporal_features.append(temporal.cpu().numpy())
            targets.extend(labels.numpy().tolist())

    return (
        np.concatenate(cnn_features),
        np.concatenate(temporal_features),
        np.asarray(targets)
    )


def evaluate_linear(features_train, labels_train, features_test, labels_test):
    scaler = StandardScaler()

    features_train = scaler.fit_transform(features_train)
    features_test = scaler.transform(features_test)

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED
    )

    classifier.fit(features_train, labels_train)
    predictions = classifier.predict(features_test)

    return (
        accuracy_score(labels_test, predictions),
        f1_score(
            labels_test, predictions,
            average="macro", zero_division=0
        )
    )


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    videos, labels, class_names = select_videos()

    print("Selected evaluation videos:", len(videos))
    print("Selected classes:", len(np.unique(labels)))
    print("Pretraining videos excluded by exact path:", True)

    # Each class needs enough videos for a stratified split.
    unique, counts = np.unique(labels, return_counts=True)
    eligible = set(unique[counts >= 3])

    keep = np.asarray([label in eligible for label in labels])
    videos = [path for path, use in zip(videos, keep) if use]
    labels = labels[keep]

    if len(np.unique(labels)) < 2:
        raise RuntimeError(
            "Not enough classes remain. Review video selection."
        )

    indices = np.arange(len(videos))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    train_paths = [videos[i] for i in train_idx]
    test_paths = [videos[i] for i in test_idx]

    y_train = labels[train_idx]
    y_test = labels[test_idx]

    train_dataset = VideoSequenceDataset(train_paths, y_train)
    test_dataset = VideoSequenceDataset(test_paths, y_test)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    model = TemporalVideoEncoder().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.frame_encoder.load_state_dict(checkpoint)

    for parameter in model.frame_encoder.parameters():
        parameter.requires_grad = False

    # Freeze CNN batch-normalization statistics.
    model.frame_encoder.eval()

    optimizer = torch.optim.Adam(
        list(model.temporal_encoder.parameters())
        + list(model.video_projection.parameters()),
        lr=LEARNING_RATE
    )

    classifier_head = nn.Linear(
        128, len(np.unique(labels))
    ).to(DEVICE)

    optimizer.add_param_group({
        "params": classifier_head.parameters()
    })

    loss_function = nn.CrossEntropyLoss()

    # Train the temporal encoder and classification head.
    for epoch in range(EPOCHS):
        model.train()
        model.frame_encoder.eval()

        total_loss = 0.0
        total_examples = 0

        for videos_batch, labels_batch in train_loader:
            videos_batch = videos_batch.to(DEVICE)
            labels_batch = labels_batch.to(DEVICE)

            batch_size, num_frames, channels, height, width = (
                videos_batch.shape
            )

            frames = videos_batch.reshape(
                batch_size * num_frames,
                channels, height, width
            )

            with torch.no_grad():
                frame_features, _ = model.frame_encoder(frames)

            frame_features = frame_features.reshape(
                batch_size, num_frames, -1
            )

            temporal_output, _ = model.temporal_encoder(
                frame_features
            )

            video_embedding = model.video_projection(
                temporal_output[:, -1, :]
            )

            logits = classifier_head(video_embedding)
            loss = loss_function(logits, labels_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_size
            total_examples += batch_size

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Training loss: {total_loss / total_examples:.4f}"
        )

    # Evaluate CNN-only and trained CNN + GRU on the same test videos.
    model.eval()

    cnn_train, temporal_train, _ = extract_features(
        model, train_loader
    )
    cnn_test, temporal_test, _ = extract_features(
        model, test_loader
    )

    cnn_accuracy, cnn_f1 = evaluate_linear(
        cnn_train, y_train, cnn_test, y_test
    )

    # This evaluates the learned temporal representation with a
    # linear classifier, separate from the trained neural head.
    temporal_accuracy, temporal_f1 = evaluate_linear(
        temporal_train, y_train, temporal_test, y_test
    )

    output_path = Path("outputs/temporal_experiment_results.txt")
    output_path.parent.mkdir(exist_ok=True)

    report = (
        "\nFINAL COMPARISON\n"
        f"CNN-only accuracy: {cnn_accuracy:.4f}\n"
        f"CNN-only macro F1: {cnn_f1:.4f}\n"
        f"CNN + GRU accuracy: {temporal_accuracy:.4f}\n"
        f"CNN + GRU macro F1: {temporal_f1:.4f}\n"
        f"Training videos: {len(train_idx)}\n"
        f"Test videos: {len(test_idx)}\n"
        f"Classes: {len(np.unique(labels))}\n"
        "\nNote: Results are preliminary and use a small subset.\n"
        "The GRU was trained with labeled training videos.\n"
    )

    print(report)
    output_path.write_text(report, encoding="utf-8")
    print("Results saved to:", output_path)


if __name__ == "__main__":
    main()
