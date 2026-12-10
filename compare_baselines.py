import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from self_supervised_model import FrameEncoder


SEED = 42
BATCH_SIZE = 2
DEVICE = torch.device("cpu")

PROJECT_DIR = Path.cwd()
DATASET_DIR = Path(r"C:\Users\Admin\Downloads\UCF101\UCF-101")
OUTPUT_DIR = PROJECT_DIR / "outputs"

CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "self_supervised_encoder.pth"
PRETRAINING_PATHS_FILE = OUTPUT_DIR / "pretraining_video_paths.txt"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class EvaluationDataset(Dataset):
    def __init__(self, video_paths, labels):
        self.video_paths = video_paths
        self.labels = labels

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, index):
        import cv2

        path = self.video_paths[index]
        cap = cv2.VideoCapture(str(path))

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            raise RuntimeError(f"Cannot read video: {path}")

        frame_indices = np.linspace(0, total_frames - 1, 8).astype(int)
        frames = []

        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if not success:
                frame = np.zeros((112, 112, 3), dtype=np.uint8)
            else:
                frame = cv2.resize(frame, (112, 112))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frames.append(frame)

        cap.release()

        video = np.stack(frames).astype(np.float32) / 255.0
        video = torch.from_numpy(video).permute(0, 3, 1, 2)

        return video, self.labels[index]


def select_evaluation_videos():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

    if not PRETRAINING_PATHS_FILE.exists():
        raise FileNotFoundError(
            "Missing outputs/pretraining_video_paths.txt. "
            "Run save_pretraining_paths.py first."
        )

    with open(PRETRAINING_PATHS_FILE, "r", encoding="utf-8") as file:
        pretrained_paths = {
            str(Path(line.strip()).resolve()).lower()
            for line in file
            if line.strip()
        }

    classes = sorted(
        folder.name for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    if len(classes) > 20:
        class_indices = np.linspace(0, len(classes) - 1, 20).astype(int)
        classes = [classes[i] for i in class_indices]

    video_paths = []
    labels = []
    class_names = []

    for class_name in classes:
        class_dir = DATASET_DIR / class_name
        files = sorted(class_dir.glob("*.avi"))

        if not files:
            continue

        count = min(15, len(files))
        indices = np.linspace(0, len(files) - 1, count).astype(int)

        candidates = [files[i] for i in indices]

        for path in candidates:
            resolved = str(path.resolve()).lower()

            # Exclude videos used for self-supervised pretraining.
            if resolved in pretrained_paths:
                continue

            video_paths.append(path)
            labels.append(class_name)

        class_names.append(class_name)

    # Keep only classes that have at least four remaining videos.
    counts = {name: labels.count(name) for name in set(labels)}
    valid_classes = {name for name, count in counts.items() if count >= 4}

    selected = [
        (path, label)
        for path, label in zip(video_paths, labels)
        if label in valid_classes
    ]

    video_paths = [item[0] for item in selected]
    labels = [item[1] for item in selected]

    if len(video_paths) == 0:
        raise RuntimeError("No suitable evaluation videos found.")

    print(f"Evaluation videos: {len(video_paths)}")
    print(f"Evaluation classes: {len(set(labels))}")
    print(f"Pretraining paths excluded: {len(pretrained_paths)}")

    return video_paths, labels


def make_split(labels):
    indices = np.arange(len(labels))
    labels_array = np.array(labels)

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels_array
    )

    return train_indices, test_indices


def extract_features(model, loader):
    all_features = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for batch_number, (videos, labels) in enumerate(loader, start=1):
            batch_size, frames, channels, height, width = videos.shape

            frames = videos.reshape(
                batch_size * frames, channels, height, width
            ).to(DEVICE)

            frame_features, _ = model(frames)

            frame_features = frame_features.reshape(
                batch_size, -1, frame_features.shape[-1]
            )

            video_features = frame_features.mean(dim=1)

            all_features.append(video_features.cpu().numpy())
            all_labels.extend(labels)

            if batch_number % 20 == 0:
                print(f"  Processed batches: {batch_number}")

    return np.concatenate(all_features), np.array(all_labels)


def evaluate_model(name, features, labels, train_indices, test_indices):
    X_train = features[train_indices]
    X_test = features[test_indices]
    y_train = labels[train_indices]
    y_test = labels[test_indices]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED
    )

    classifier.fit(X_train, y_train)
    predictions = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    weighted_f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    print(f"\n{name}")
    print("-" * 45)
    print(f"Accuracy:   {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1:   {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    return {
        "name": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


def main():
    set_seed(SEED)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    print("Selecting evaluation videos...")
    video_paths, labels = select_evaluation_videos()

    loader = DataLoader(
        EvaluationDataset(video_paths, labels),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nCreating the trained encoder...")
    trained_model = FrameEncoder(feature_dim=128).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    trained_model.load_state_dict(checkpoint)
    trained_model.eval()

    print("Creating a reproducible random encoder...")
    set_seed(12345)
    random_model = FrameEncoder(feature_dim=128).to(DEVICE)
    random_model.eval()

    print("\nExtracting features from the trained encoder...")
    trained_features, trained_labels = extract_features(trained_model, loader)

    print("\nExtracting features from the random encoder...")
    random_features, random_labels = extract_features(random_model, loader)

    if not np.array_equal(trained_labels, random_labels):
        raise RuntimeError("Feature labels do not match.")

    labels = trained_labels

    print("\nCreating one shared train/test split...")
    train_indices, test_indices = make_split(labels)

    print(f"Training samples: {len(train_indices)}")
    print(f"Testing samples:  {len(test_indices)}")

    results = []

    results.append(
        evaluate_model(
            "Random CNN Encoder",
            random_features,
            labels,
            train_indices,
            test_indices
        )
    )

    results.append(
        evaluate_model(
            "Self-Supervised Trained Encoder",
            trained_features,
            labels,
            train_indices,
            test_indices
        )
    )

    output_file = OUTPUT_DIR / "baseline_comparison.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:
        file.write("SELF-SUPERVISED VIDEO LEARNING: BASELINE COMPARISON\n")
        file.write("=" * 55 + "\n")
        file.write(f"Evaluation videos: {len(video_paths)}\n")
        file.write(f"Evaluation classes: {len(set(labels))}\n")
        file.write(f"Training samples: {len(train_indices)}\n")
        file.write(f"Testing samples: {len(test_indices)}\n\n")

        for result in results:
            file.write(f"{result['name']}\n")
            file.write(f"Accuracy: {result['accuracy']:.4f}\n")
            file.write(f"Macro F1: {result['macro_f1']:.4f}\n")
            file.write(f"Weighted F1: {result['weighted_f1']:.4f}\n\n")

        difference = (
            results[1]["accuracy"] - results[0]["accuracy"]
        ) * 100

        file.write(
            f"Trained encoder accuracy difference vs random: "
            f"{difference:+.2f} percentage points\n"
        )

    print(f"\nResults saved to: {output_file}")
    print("\nBaseline comparison completed.")


if __name__ == "__main__":
    main()
