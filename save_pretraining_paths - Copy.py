import os
import numpy as np

DATASET_ROOT = r"C:\Users\Admin\Downloads\UCF101\UCF-101"
NUM_CLASSES = 20
VIDEOS_PER_CLASS = 5

classes = sorted(
    name for name in os.listdir(DATASET_ROOT)
    if os.path.isdir(os.path.join(DATASET_ROOT, name))
)

number_to_select = min(NUM_CLASSES, len(classes))

if number_to_select == 1:
    selected_classes = [classes[0]]
else:
    class_indices = np.linspace(
        0, len(classes) - 1, number_to_select, dtype=int
    )
    selected_classes = [classes[i] for i in class_indices]

selected_paths = []

for class_name in selected_classes:
    class_dir = os.path.join(DATASET_ROOT, class_name)

    videos = sorted(
        filename for filename in os.listdir(class_dir)
        if filename.lower().endswith(".avi")
    )

    count = min(VIDEOS_PER_CLASS, len(videos))

    if count == 0:
        continue

    if count == 1:
        video_indices = [0]
    else:
        video_indices = np.linspace(
            0, len(videos) - 1, count, dtype=int
        )

    for index in video_indices:
        selected_paths.append(
            os.path.normcase(
                os.path.abspath(
                    os.path.join(class_dir, videos[index])
                )
            )
        )

os.makedirs("outputs", exist_ok=True)

output_path = os.path.join(
    "outputs", "pretraining_video_paths.txt"
)

with open(output_path, "w", encoding="utf-8") as file:
    file.write("\n".join(selected_paths))

print("Pretraining video paths saved:", len(selected_paths))
print("Output:", os.path.abspath(output_path))
