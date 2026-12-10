import os
import cv2
import numpy as np
import torch

from video_dataset import UCF101Dataset
from self_supervised_model import FrameEncoder

DATASET_PATH = r"C:\Users\Admin\Downloads\UCF101\UCF-101"
CHECKPOINT_PATH = "checkpoints/self_supervised_encoder.pth"
OUTPUT_DIR = "outputs"

DEVICE = torch.device("cpu")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading trained model...")

    model = FrameEncoder(feature_dim=128).to(DEVICE)
    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()

    print("Model loaded successfully!")

    dataset = UCF101Dataset(
        root_dir=DATASET_PATH,
        max_videos=5
    )

    all_video_features = []

    print("\nExtracting video representations...")

    with torch.no_grad():
        for index in range(len(dataset)):
            video = dataset[index]

            if video.abs().sum().item() == 0:
                print(f"Skipping invalid video at index {index}")
                continue

            video = video.to(DEVICE)

            batch_size, channels, height, width = video.shape
            video = video.reshape(
                batch_size * 1, channels, height, width
            )

            frame_features, _ = model(video)

            video_representation = frame_features.mean(dim=0)

            all_video_features.append(
                video_representation.cpu().numpy()
            )

            print(
                f"Video {index + 1}/{len(dataset)} | "
                f"Feature shape: {tuple(video_representation.shape)}"
            )

    if not all_video_features:
        print("No valid video features were extracted.")
        return

    features = np.stack(all_video_features)

    output_path = os.path.join(
        OUTPUT_DIR,
        "video_representations.npy"
    )

    np.save(output_path, features)

    print("\nFeature extraction completed!")
    print("Number of valid videos:", len(features))
    print("Feature matrix shape:", features.shape)
    print("Saved to:", os.path.abspath(output_path))


if __name__ == "__main__":
    main()
