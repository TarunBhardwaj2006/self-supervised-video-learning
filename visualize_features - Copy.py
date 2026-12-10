import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

FEATURE_PATH = os.path.join(
    "outputs",
    "video_representations.npy"
)

def main():
    print("Loading video representations...")

    features = np.load(FEATURE_PATH)

    print("Original feature shape:", features.shape)

    if features.shape[0] < 2:
        print("Need at least 2 videos for PCA visualization.")
        return

    print("Applying PCA...")

    pca = PCA(n_components=2)
    reduced_features = pca.fit_transform(features)

    explained_variance = pca.explained_variance_ratio_.sum()

    plt.figure(figsize=(9, 6))

    plt.scatter(
        reduced_features[:, 0],
        reduced_features[:, 1],
        s=100
    )

    for index, point in enumerate(reduced_features):
        plt.annotate(
            f"Video {index + 1}",
            (point[0], point[1]),
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.title("PCA Visualization of Video Representations")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(
        "outputs",
        "feature_visualization.png"
    )

    plt.savefig(output_path, dpi=150)
    print("Explained variance ratio:", round(explained_variance, 4))
    print("Visualization saved to:", os.path.abspath(output_path))

    plt.show()


if __name__ == "__main__":
    main()
