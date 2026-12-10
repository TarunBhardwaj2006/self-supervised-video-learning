import numpy as np
import matplotlib.pyplot as plt
import os

file_path = os.path.join(
"processed_frames",
"sample_frames.npy"
)

frames = np.load(file_path)

print("Frames shape:", frames.shape)
print("Data type:", frames.dtype)

fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(frames[i])
    ax.set_title(f"Frame {i + 1}")
    ax.axis("off")

plt.tight_layout()
plt.show()
