import os
import cv2
import numpy as np
import torch

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from self_supervised_model import FrameEncoder


DATASET_PATH = r"C:\Users\Admin\Downloads\UCF101\UCF-101"
CHECKPOINT_PATH = "checkpoints/self_supervised_encoder.pth"
PRETRAIN_PATHS = "outputs/pretraining_video_paths.txt"

MAX_CLASSES = 20
VIDEOS_PER_CLASS = 15
NUM_FRAMES = 8
IMAGE_SIZE = 112
SEED = 42
DEVICE = torch.device("cpu")


def load_pretraining_paths():
    with open(PRETRAIN_PATHS, "r", encoding="utf-8") as file:
        return {
            os.path.normcase(os.path.abspath(line.strip()))
            for line in file
            if line.strip()
        }


def collect_videos(pretraining_paths):
    samples = []

    categories = sorted(
        name for name in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, name))
    )

    number_to_select = min(MAX_CLASSES, len(categories))

    if number_to_select == 1:
        categories = categories[:1]
    else:
        positions = np.linspace(
            0, len(categories) - 1, number_to_select, dtype=int
        )
        categories = [categories[i] for i in positions]

    excluded_count = 0

    for category in categories:
        category_path = os.path.join(DATASET_PATH, category)

        videos = sorted(
            filename for filename in os.listdir(category_path)
            if filename.lower().endswith(".avi")
        )

        # Select videos spread across the class folder.
        count = min(VIDEOS_PER_CLASS, len(videos))

        if count == 0:
            continue

        if count == 1:
            positions = [0]
        else:
            positions = np.linspace(
                0, len(videos) - 1, count, dtype=int
            )

        for index in positions:
            video_path = os.path.normcase(
                os.path.abspath(
                    os.path.join(category_path, videos[index])
                )
            )

            # Never evaluate videos used for encoder pretraining.
            if video_path in pretraining_paths:
                excluded_count += 1
                continue

            samples.append((video_path, category))

    print("Pretraining videos excluded:", excluded_count)
    return samples


def extract_video_frames(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int)
    frames = []

    for frame_index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if not success:
            cap.release()
            return None

        frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame.astype(np.float32) / 255.0
        frames.append(frame)

    cap.release()

    video = np.stack(frames)
    return torch.from_numpy(video).permute(0, 3, 1, 2)


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not os.path.isfile(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not os.path.isfile(PRETRAIN_PATHS):
        raise FileNotFoundError(
            f"Pretraining path list not found: {PRETRAIN_PATHS}"
        )

    print("Loading trained encoder...")

    model = FrameEncoder(feature_dim=128).to(DEVICE)
    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()

    pretraining_paths = load_pretraining_paths()
    samples = collect_videos(pretraining_paths)

    print("Evaluation videos remaining:", len(samples))
    print("Action classes available:", len(set(label for _, label in samples)))

    features = []
    labels = []

    print("\nExtracting video representations...")

    with torch.no_grad():
        for index, (video_path, label) in enumerate(samples):
            video = extract_video_frames(video_path)

            if video is None:
                print("Skipping unreadable video:", video_path)
                continue

            frame_features, _ = model(video.to(DEVICE))
            representation = frame_features.mean(dim=0)

            features.append(representation.cpu().numpy())
            labels.append(label)

            if (index + 1) % 10 == 0 or index + 1 == len(samples):
                print(f"Processed videos: {index + 1}/{len(samples)}")

    if len(features) == 0:
        raise RuntimeError("No valid evaluation videos were found.")

    X = np.asarray(features)
    labels = np.asarray(labels)

    # Keep classes with enough examples for a small train/test split.
    eligible_classes = sorted(
        category for category in np.unique(labels)
        if np.sum(labels == category) >= 3
    )

    train_indices = []
    test_indices = []

    # Split independently within each class.
    rng = np.random.default_rng(SEED)

    for category in eligible_classes:
        indices = np.where(labels == category)[0]
        rng.shuffle(indices)

        test_count = max(1, int(round(len(indices) * 0.30)))
        test_count = min(test_count, len(indices) - 1)

        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])

    if not train_indices or not test_indices:
        raise RuntimeError("Not enough videos for train/test evaluation.")

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train_text = labels[train_indices]
    y_test_text = labels[test_indices]

    # Retain only classes represented in both splits.
    shared_classes = sorted(set(y_train_text) & set(y_test_text))

    train_mask = np.isin(y_train_text, shared_classes)
    test_mask = np.isin(y_test_text, shared_classes)

    X_train = X_train[train_mask]
    y_train_text = y_train_text[train_mask]
    X_test = X_test[test_mask]
    y_test_text = y_test_text[test_mask]

    encoder = LabelEncoder()
    encoder.fit(shared_classes)

    y_train = encoder.transform(y_train_text)
    y_test = encoder.transform(y_test_text)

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

    print("\nLeakage-aware evaluation complete!")
    print("Training videos:", len(y_train))
    print("Testing videos:", len(y_test))
    print("Classes evaluated:", len(shared_classes))
    print(f"Test accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_,
            zero_division=0
        )
    )

    from sklearn.metrics import confusion_matrix

    os.makedirs("outputs", exist_ok=True)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_))
    )

    np.save("outputs/action_confusion_matrix.npy", matrix)
    np.save("outputs/action_class_names.npy", encoder.classes_)

    print("Confusion matrix saved to outputs/action_confusion_matrix.npy")
    print("Class names saved to outputs/action_class_names.npy")


if __name__ == "__main__":
    main()
