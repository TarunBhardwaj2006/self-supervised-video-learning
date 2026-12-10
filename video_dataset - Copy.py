import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

DATASET_PATH = r"C:\Users\Admin\Downloads\UCF101\UCF-101"

NUM_FRAMES = 8
IMAGE_SIZE = 112
MAX_VIDEOS = 100


class UCF101Dataset(Dataset):

    def __init__(self, root_dir, max_videos=MAX_VIDEOS):
        self.video_paths = []

        for category in sorted(os.listdir(root_dir)):
            category_path = os.path.join(root_dir, category)

            if not os.path.isdir(category_path):
                continue

            for filename in sorted(os.listdir(category_path)):
                if filename.lower().endswith(".avi"):
                    self.video_paths.append(
                        os.path.join(category_path, filename)
                    )

                    if len(self.video_paths) >= max_videos:
                        break

            if len(self.video_paths) >= max_videos:
                break

        print("Videos selected:", len(self.video_paths))

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, index):
        video_path = self.video_paths[index]

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not cap.isOpened() or total_frames <= 0:
            cap.release()
            return torch.zeros(NUM_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)

        indices = np.linspace(
            0, total_frames - 1, NUM_FRAMES, dtype=int
        )

        frames = []

        for frame_index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if success:
                frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = frame.astype(np.float32) / 255.0
                frames.append(frame)

        cap.release()

        if len(frames) != NUM_FRAMES:
            return torch.zeros(NUM_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE)

        video = np.stack(frames)
        video = torch.from_numpy(video).permute(0, 3, 1, 2)

        return video


def main():
    dataset = UCF101Dataset(DATASET_PATH)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

    batch = next(iter(loader))

    print("Batch shape:", tuple(batch.shape))
    print("Data type:", batch.dtype)
    print("Minimum pixel value:", batch.min().item())
    print("Maximum pixel value:", batch.max().item())
    print("Dataset loader working successfully!")


if __name__ == "__main__":
    main()
