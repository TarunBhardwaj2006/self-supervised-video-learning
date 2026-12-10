from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from self_supervised_model import FrameEncoder


# ---------------- CONFIGURATION ----------------

DATASET_ROOT = Path(r"C:\Users\Admin\Downloads\UCF101\UCF-101")

PRETRAIN_PATHS = Path("outputs/pretraining_video_paths.txt")

OUTPUT_CHECKPOINT = Path(
    "checkpoints/self_supervised_encoder_v2.pth"
)

NUM_FRAMES = 4
IMAGE_SIZE = 112

BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.001
TEMPERATURE = 0.5
SEED = 42

DEVICE = torch.device("cpu")


# ---------------- REPRODUCIBILITY ----------------

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------- VIDEO DATASET ----------------

class ContrastiveVideoDataset(Dataset):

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

        if frame_count <= 0:
            capture.release()
            raise RuntimeError(
                f"Video has no readable frames: {video_path}"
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
                    f"Frame extraction failed: {video_path}"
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

    @staticmethod
    def augment_video(video):
        # Use one spatial flip decision for the entire sequence.
        if torch.rand(1).item() < 0.5:
            video = torch.flip(video, dims=[3])

        # Apply consistent brightness and contrast to all frames.
        brightness = torch.empty(1).uniform_(0.8, 1.2).item()
        contrast = torch.empty(1).uniform_(0.8, 1.2).item()

        mean = video.mean(dim=(1, 2, 3), keepdim=True)

        video = (video - mean) * contrast + mean
        video = video * brightness

        return video.clamp(0.0, 1.0)

    def __getitem__(self, index):
        video = self.load_frames(
            self.video_paths[index]
        )

        view1 = self.augment_video(video.clone())
        view2 = self.augment_video(video.clone())

        return view1, view2


# ---------------- VIDEO-LEVEL CONTRASTIVE LOSS ----------------

def contrastive_loss(z1, z2, temperature=0.5):

    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    batch_size = z1.size(0)

    representations = torch.cat(
        [z1, z2],
        dim=0
    )

    similarity = torch.matmul(
        representations,
        representations.T
    ) / temperature

    mask = torch.eye(
        2 * batch_size,
        dtype=torch.bool,
        device=similarity.device
    )

    similarity = similarity.masked_fill(
        mask,
        -1e9
    )

    targets = torch.cat([
        torch.arange(
            batch_size,
            2 * batch_size,
            device=similarity.device
        ),
        torch.arange(
            0,
            batch_size,
            device=similarity.device
        )
    ])

    return F.cross_entropy(similarity, targets)


# ---------------- ENCODER ----------------

def encode_video(model, video_batch):

    batch_size, num_frames, channels, height, width = (
        video_batch.shape
    )

    frames = video_batch.reshape(
        batch_size * num_frames,
        channels,
        height,
        width
    )

    features, embeddings = model(frames)

    # Aggregate frame embeddings into a video-level embedding.
    embeddings = embeddings.reshape(
        batch_size,
        num_frames,
        -1
    )

    video_embeddings = embeddings.mean(dim=1)

    return video_embeddings


# ---------------- TRAINING ----------------

def main():

    if not PRETRAIN_PATHS.exists():
        raise FileNotFoundError(
            f"Missing file: {PRETRAIN_PATHS}"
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

        if DATASET_ROOT.resolve() not in path.resolve().parents:
            raise ValueError(
                f"Video lies outside dataset root: {path}"
            )

    print("Pretraining videos:", len(video_paths))
    print("Frames per video:", NUM_FRAMES)
    print("Batch size:", BATCH_SIZE)
    print("Device:", DEVICE)

    dataset = ContrastiveVideoDataset(video_paths)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=True,
        generator=generator
    )

    model = FrameEncoder().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    OUTPUT_CHECKPOINT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        batches = 0

        for view1, view2 in loader:

            view1 = view1.to(DEVICE)
            view2 = view2.to(DEVICE)

            z1 = encode_video(model, view1)
            z2 = encode_video(model, view2)

            loss = contrastive_loss(
                z1,
                z2,
                temperature=TEMPERATURE
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        average_loss = total_loss / max(batches, 1)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Video-level contrastive loss: {average_loss:.4f}"
        )

    # Save separately; preserve the original checkpoint.
    torch.save(
        model.state_dict(),
        OUTPUT_CHECKPOINT
    )

    print("\nTraining completed!")
    print("New checkpoint saved to:", OUTPUT_CHECKPOINT)
    print("Original checkpoint remains unchanged.")


if __name__ == "__main__":
    main()
