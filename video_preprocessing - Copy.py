import os
import cv2
import numpy as np

DATASET_PATH = r"C:\Users\Admin\Downloads\UCF101\UCF-101"
OUTPUT_PATH = "processed_frames"
NUM_FRAMES = 8


def extract_frames(video_path, num_frames=NUM_FRAMES):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: Could not open video:", video_path)
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []

    for frame_index in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if success:
            frame = cv2.resize(frame, (112, 112))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

    cap.release()

    if not frames:
        print("ERROR: No frames extracted.")
        return None

    return np.array(frames, dtype=np.uint8)


def main():
    print("SELF-SUPERVISED VIDEO LEARNING")
    print("-" * 40)

    if not os.path.isdir(DATASET_PATH):
        print("Dataset folder not found:", DATASET_PATH)
        return

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    categories = sorted(os.listdir(DATASET_PATH))
    categories = [
        c for c in categories
        if os.path.isdir(os.path.join(DATASET_PATH, c))
    ]

    if not categories:
        print("No category folders found.")
        return

    category = categories[0]
    category_path = os.path.join(DATASET_PATH, category)
    videos = sorted([
        f for f in os.listdir(category_path)
        if f.lower().endswith(".avi")
    ])

    if not videos:
        print("No AVI videos found in:", category)
        return

    video_name = videos[0]
    video_path = os.path.join(category_path, video_name)

    print("Category:", category)
    print("Video:", video_name)

    frames = extract_frames(video_path)

    if frames is None:
        print("Frame extraction failed.")
        return

    output_file = os.path.join(OUTPUT_PATH, "sample_frames.npy")
    np.save(output_file, frames)

    print("SUCCESS: Frames extracted!")
    print("Frames shape:", frames.shape)
    print("Saved to:", os.path.abspath(output_file))


if __name__ == "__main__":
    main()
