from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from self_supervised_model import FrameEncoder


SEED = 42
DEVICE = torch.device("cpu")
BATCH_SIZE = 2

DATASET_DIR = Path(r"C:\Users\Admin\Downloads\UCF101\UCF-101")
OUTPUT_DIR = Path("outputs")
CHECKPOINT_PATH = Path("checkpoints/self_supervised_encoder.pth")
PRETRAINING_PATHS_FILE = OUTPUT_DIR / "pretraining_video_paths.txt"


class VideoDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total <= 0:
            cap.release()
            raise RuntimeError(f"Unreadable video: {path}")

        indices = np.linspace(0, total - 1, 8).astype(int)
        frames = []

        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()

            if not ok:
                frame = np.zeros((112, 112, 3), dtype=np.uint8)
            else:
                frame = cv2.resize(frame, (112, 112))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frames.append(frame)

        cap.release()

        video = np.asarray(frames, dtype=np.float32) / 255.0
        video = torch.from_numpy(video).permute(0, 3, 1, 2)

        return video, self.labels[idx]


def select_videos():
    with open(PRETRAINING_PATHS_FILE, encoding="utf-8") as f:
        pretrained = {
            str(Path(line.strip()).resolve()).lower()
            for line in f if line.strip()
        }

    class_dirs = sorted(
        d for d in DATASET_DIR.iterdir() if d.is_dir()
    )

    selected_indices = np.linspace(
        0, len(class_dirs) - 1, min(20, len(class_dirs))
    ).astype(int)

    paths, labels = [], []

    for class_idx in selected_indices:
        folder = class_dirs[class_idx]
        files = sorted(folder.glob("*.avi"))

        if not files:
            continue

        count = min(15, len(files))
        indices = np.linspace(0, len(files) - 1, count).astype(int)

        for i in indices:
            path = files[i]

            if str(path.resolve()).lower() in pretrained:
                continue

            paths.append(path)
            labels.append(folder.name)

    counts = {label: labels.count(label) for label in set(labels)}
    valid = {label for label, count in counts.items() if count >= 4}

    filtered = [
        (p, label) for p, label in zip(paths, labels) if label in valid
    ]

    return [x[0] for x in filtered], [x[1] for x in filtered]


def extract_representations(model, loader):
    feature_list = []
    embedding_list = []
    label_list = []

    model.eval()

    with torch.no_grad():
        for batch_no, (videos, labels) in enumerate(loader, start=1):
            batch, time, channels, height, width = videos.shape

            frames = videos.reshape(
                batch * time, channels, height, width
            ).to(DEVICE)

            features, embeddings = model(frames)

            features = features.reshape(batch, time, -1).mean(dim=1)
            embeddings = embeddings.reshape(batch, time, -1).mean(dim=1)

            feature_list.append(features.cpu().numpy())
            embedding_list.append(embeddings.cpu().numpy())
            label_list.extend(labels)

            if batch_no % 20 == 0:
                print(f"Processed batches: {batch_no}")

    return (
        np.concatenate(feature_list),
        np.concatenate(embedding_list),
        np.asarray(label_list)
    )


def evaluate(name, X, y, train_idx, test_idx):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED
    )

    model.fit(X_train, y[train_idx])
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y[test_idx], predictions)
    macro_f1 = f1_score(
        y[test_idx], predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y[test_idx], predictions, average="weighted", zero_division=0
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    return {
        "name": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(DATASET_DIR)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not PRETRAINING_PATHS_FILE.exists():
        raise FileNotFoundError(PRETRAINING_PATHS_FILE)

    print("Selecting videos...")
    paths, labels = select_videos()

    print("Videos:", len(paths))
    print("Classes:", len(set(labels)))

    loader = DataLoader(
        VideoDataset(paths, labels),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nLoading trained encoder...")
    trained = FrameEncoder(feature_dim=128).to(DEVICE)
    state = torch.load(
        CHECKPOINT_PATH, map_location=DEVICE, weights_only=True
    )
    trained.load_state_dict(state)

    print("Creating random encoder...")
    torch.manual_seed(12345)
    random_model = FrameEncoder(feature_dim=128).to(DEVICE)

    print("\nExtracting trained representations...")
    trained_features, trained_embeddings, y = extract_representations(
        trained, loader
    )

    print("\nExtracting random CNN features...")
    random_features, _, random_labels = extract_representations(
        random_model, loader
    )

    if not np.array_equal(y, random_labels):
        raise RuntimeError("Labels do not match between representations.")

    # Use one shared stratified split for every experiment.
    all_indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=0.30,
        random_state=SEED,
        stratify=y
    )

    print("\nShared evaluation split")
    print("Training samples:", len(train_idx))
    print("Testing samples:", len(test_idx))

    results = [
        evaluate(
            "Random CNN features",
            random_features, y, train_idx, test_idx
        ),
        evaluate(
            "Trained CNN features",
            trained_features, y, train_idx, test_idx
        ),
        evaluate(
            "Trained projection embeddings",
            trained_embeddings, y, train_idx, test_idx
        )
    ]

    OUTPUT_DIR.mkdir(exist_ok=True)

    output = OUTPUT_DIR / "feature_ablation_results.txt"

    with open(output, "w", encoding="utf-8") as f:
        f.write("FEATURE ABLATION EXPERIMENT\n")
        f.write("=" * 40 + "\n")
        f.write(f"Evaluation videos: {len(y)}\n")
        f.write(f"Classes: {len(set(y))}\n")
        f.write(f"Train samples: {len(train_idx)}\n")
        f.write(f"Test samples: {len(test_idx)}\n\n")

        for result in results:
            f.write(result["name"] + "\n")
            f.write(f"Accuracy: {result['accuracy']:.4f}\n")
            f.write(f"Macro F1: {result['macro_f1']:.4f}\n")
            f.write(f"Weighted F1: {result['weighted_f1']:.4f}\n\n")

    print("\nResults saved to:", output.resolve())


if __name__ == "__main__":
    main()
