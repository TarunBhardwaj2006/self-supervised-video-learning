from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from self_supervised_model import FrameEncoder


SEED = 42
DEVICE = torch.device("cpu")

DATASET_DIR = Path(r"C:\Users\Admin\Downloads\UCF101\UCF-101")
CHECKPOINT_PATH = Path("checkpoints/self_supervised_encoder.pth")


def load_frame(video_path):
    cap = cv2.VideoCapture(str(video_path))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    frame_index = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    success, frame = cap.read()
    cap.release()

    if not success:
        return None

    frame = cv2.resize(frame, (112, 112))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame = frame.astype(np.float32) / 255.0

    tensor = torch.from_numpy(frame)
    tensor = tensor.permute(2, 0, 1)

    return tensor


def get_embeddings(model, frames):
    model.eval()

    with torch.no_grad():
        frames = frames.to(DEVICE)
        features, embeddings = model(frames)

        features = F.normalize(features, dim=1)
        embeddings = F.normalize(embeddings, dim=1)

    return features, embeddings


def report_similarity(name, vectors):
    similarity = vectors @ vectors.T

    mask = ~torch.eye(
        similarity.shape[0],
        dtype=torch.bool
    )

    off_diagonal = similarity[mask]

    print(f"\n{name}")
    print("-" * 45)
    print(
        "Mean pairwise cosine similarity:",
        round(off_diagonal.mean().item(), 4)
    )
    print(
        "Std pairwise cosine similarity:",
        round(off_diagonal.std().item(), 4)
    )
    print(
        "Minimum pairwise similarity:",
        round(off_diagonal.min().item(), 4)
    )
    print(
        "Maximum pairwise similarity:",
        round(off_diagonal.max().item(), 4)
    )


def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    random.seed(SEED)
    torch.manual_seed(SEED)

    videos = []

    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        files = sorted(class_dir.glob("*.avi"))

        if files:
            videos.append((files[len(files) // 2], class_dir.name))

    random.shuffle(videos)
    videos = videos[:32]

    frames = []
    labels = []

    for path, label in videos:
        frame = load_frame(path)

        if frame is not None:
            frames.append(frame)
            labels.append(label)

    if len(frames) < 3:
        raise RuntimeError("Not enough readable videos.")

    frames = torch.stack(frames)

    print("Actual dataset frames loaded:", len(frames))
    print("Different action labels:", len(set(labels)))

    trained_model = FrameEncoder(feature_dim=128).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    trained_model.load_state_dict(checkpoint)

    torch.manual_seed(12345)
    random_model = FrameEncoder(feature_dim=128).to(DEVICE)

    trained_features, trained_embeddings = get_embeddings(
        trained_model, frames
    )

    random_features, random_embeddings = get_embeddings(
        random_model, frames
    )

    report_similarity("Trained CNN features", trained_features)
    report_similarity("Trained projection embeddings", trained_embeddings)
    report_similarity("Random CNN features", random_features)
    report_similarity("Random projection embeddings", random_embeddings)

    print("\nActual frame representation diagnostic completed.")


if __name__ == "__main__":
    main()
