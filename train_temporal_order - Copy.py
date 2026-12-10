from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from temporal_order_model import TemporalOrderModel


# ---------------- CONFIGURATION ----------------

PRETRAIN_PATHS = Path("outputs/pretraining_video_paths.txt")

CNN_CHECKPOINT = Path(
    "checkpoints/self_supervised_encoder.pth"
)

OUTPUT_CHECKPOINT = Path(
    "checkpoints/temporal_order_model.pth"
)

NUM_FRAMES = 4
IMAGE_SIZE = 112

BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 0.001
SEED = 42

DEVICE = torch.device("cpu")


# ---------------- REPRODUCIBILITY ----------------

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------- DATASET ----------------

class TemporalOrderDataset(Dataset):

    def __init__(self, video_paths):
        self.video_paths = video_paths

    def __len__(self):
        return len(self.video_paths)

    def load_frames(self, video_path):
        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise RuntimeError(
                f"Cannot open video: {video_path}"
            )

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if frame_count < NUM_FRAMES:
            capture.release()
            raise RuntimeError(
                f"Video has too few frames: {video_path}"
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
                    f"Could not read frame: {video_path}"
                )

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            frame = frame.astype(np.float32) / 255.0

            frames.append(
                torch.from_numpy(frame).permute(2, 0, 1)
            )

        capture.release()

        return torch.stack(frames)

    def __getitem__(self, index):
        video = self.load_frames(
            self.video_paths[index]
        )

        # Randomly choose original or shuffled order.
        if torch.rand(1).item() < 0.5:
            label = 0
        else:
            label = 1

            # Generate a non-identity permutation.
            while True:
                permutation = torch.randperm(NUM_FRAMES)

                if not torch.equal(
                    permutation,
                    torch.arange(NUM_FRAMES)
                ):
                    break

            video = video[permutation]

        return video, torch.tensor(label, dtype=torch.long)


# ---------------- TRAINING ----------------

def main():

    if not PRETRAIN_PATHS.exists():
        raise FileNotFoundError(
            f"Missing file: {PRETRAIN_PATHS}"
        )

    if not CNN_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Missing CNN checkpoint: {CNN_CHECKPOINT}"
        )

    video_paths = [
        Path(line.strip())
        for line in PRETRAIN_PATHS.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    for path in video_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Training video not found: {path}"
            )

    print("Pretraining videos:", len(video_paths))
    print("Frames per video:", NUM_FRAMES)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Device:", DEVICE)

    dataset = TemporalOrderDataset(video_paths)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        generator=generator
    )

    model = TemporalOrderModel().to(DEVICE)

    # Load the existing visual encoder weights.
    cnn_state = torch.load(
        CNN_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.frame_encoder.load_state_dict(cnn_state)

    # Freeze the CNN and train only the temporal components.
    for parameter in model.frame_encoder.parameters():
        parameter.requires_grad = False

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()

    OUTPUT_CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters)
    )

    for epoch in range(EPOCHS):

        model.train()

        # Keep the frozen CNN in evaluation mode.
        model.frame_encoder.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        for videos, labels in loader:

            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(videos)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        average_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Training accuracy: {accuracy:.2%}"
        )

    torch.save(
        model.state_dict(),
        OUTPUT_CHECKPOINT
    )

    print("\nTemporal order training completed!")
    print("Checkpoint saved to:", OUTPUT_CHECKPOINT)
    print("Existing checkpoints were not overwritten.")


if __name__ == "__main__":
    main()
