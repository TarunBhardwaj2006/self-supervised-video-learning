import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from video_dataset import UCF101Dataset
from self_supervised_model import FrameEncoder, contrastive_loss


SEED = 42
BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 0.001

# 20 action classes, 5 videos per class.
NUM_CLASSES = 20
VIDEOS_PER_CLASS = 5

DATASET_ROOT = r"C:\Users\Admin\Downloads\UCF101\UCF-101"
DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def select_balanced_videos(root_dir, num_classes, videos_per_class):
    selected_videos = []

    classes = sorted(
        name for name in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, name))
    )

    if not classes:
        raise RuntimeError(
            f"No action-class folders found in: {root_dir}"
        )

    # Spread selected classes across the sorted class list.
    number_to_select = min(num_classes, len(classes))

    if number_to_select == 1:
        selected_classes = [classes[0]]
    else:
        indices = np.linspace(
            0, len(classes) - 1, number_to_select, dtype=int
        )
        selected_classes = [classes[i] for i in indices]

    for class_name in selected_classes:
        class_dir = os.path.join(root_dir, class_name)

        videos = sorted(
            filename for filename in os.listdir(class_dir)
            if filename.lower().endswith(".avi")
        )

        if not videos:
            continue

        # Select videos spread across the class folder.
        count = min(videos_per_class, len(videos))

        if count == 1:
            indices = [0]
        else:
            indices = np.linspace(
                0, len(videos) - 1, count, dtype=int
            )

        for index in indices:
            selected_videos.append(
                (class_name, videos[index])
            )

    return selected_videos


def make_two_views(videos):
    # videos shape: (B, T, C, H, W)
    batch_size, num_frames, channels, height, width = videos.shape

    frames = videos.reshape(
        batch_size * num_frames, channels, height, width
    )

    # Two simple augmentations of each frame.
    view1 = frames.clamp(0.0, 1.0)

    flipped = torch.flip(frames, dims=[3])

    brightness = torch.empty(
        frames.size(0), 1, 1, 1
    ).uniform_(0.85, 1.15)

    view2 = (flipped * brightness).clamp(0.0, 1.0)

    return view1, view2


def main():
    print("Device:", DEVICE)
    print("Selecting videos from multiple action classes...")

    selected = select_balanced_videos(
        DATASET_ROOT,
        NUM_CLASSES,
        VIDEOS_PER_CLASS
    )

    if not selected:
        raise RuntimeError("No videos were selected.")

    selected_classes = sorted(
        set(class_name for class_name, _ in selected)
    )

    print("Selected classes:", len(selected_classes))
    print("Selected videos:", len(selected))

    for class_name in selected_classes:
        count = sum(
            1 for name, _ in selected if name == class_name
        )
        print(f"  {class_name}: {count} videos")

    # The existing dataset class accepts a maximum video count,
    # but it selects the first videos alphabetically. To preserve
    # our balanced selection, create a dedicated dataset below.
    from video_dataset import UCF101Dataset

    class BalancedVideoDataset(UCF101Dataset):
        def __init__(self, root_dir, selected_videos):
            self.root_dir = root_dir
            self.video_paths = [
                os.path.join(root_dir, class_name, filename)
                for class_name, filename in selected_videos
            ]

        def __len__(self):
            return len(self.video_paths)

        def __getitem__(self, index):
            import cv2

            video_path = self.video_paths[index]
            cap = cv2.VideoCapture(video_path)

            frames = []
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if total_frames > 0:
                frame_indices = np.linspace(
                    0, total_frames - 1, 8, dtype=int
                )
            else:
                frame_indices = np.arange(8)

            for frame_index in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (112, 112))
                frames.append(frame)

            cap.release()

            # Skip videos that OpenCV cannot decode.
            if not frames:
                return self.__getitem__((index + 1) % len(self))

            while len(frames) < 8:
                frames.append(frames[-1].copy())

            frames = np.asarray(frames[:8], dtype=np.float32) / 255.0
            video_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2)

            return video_tensor

    dataset = BalancedVideoDataset(DATASET_ROOT, selected)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=False
    )

    model = FrameEncoder(feature_dim=128).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0.0
        steps = 0

        for videos in loader:
            videos = videos.to(DEVICE)

            view1, view2 = make_two_views(videos)

            optimizer.zero_grad()

            _, z1 = model(view1)
            _, z2 = model(view2)

            loss = contrastive_loss(z1, z2)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            steps += 1

            if steps % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Step {steps}/{len(loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        average_loss = total_loss / max(steps, 1)

        print(
            f"Epoch {epoch + 1} complete | "
            f"Average loss: {average_loss:.4f}"
        )

    os.makedirs("checkpoints", exist_ok=True)

    model_path = os.path.join(
        "checkpoints",
        "self_supervised_encoder.pth"
    )

    torch.save(model.state_dict(), model_path)

    print("\nTraining finished!")
    print("Saved model:", os.path.abspath(model_path))


if __name__ == "__main__":
    main()
