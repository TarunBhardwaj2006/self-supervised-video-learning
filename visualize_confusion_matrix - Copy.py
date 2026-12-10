import os
import numpy as np
import matplotlib.pyplot as plt

MATRIX_PATH = "outputs/action_confusion_matrix.npy"
LABELS_PATH = "outputs/action_class_names.npy"


def main():
    matrix = np.load(MATRIX_PATH)
    labels = np.load(LABELS_PATH, allow_pickle=True)

    print("Confusion matrix shape:", matrix.shape)
    print("Number of displayed classes:", len(labels))

    fig, ax = plt.subplots(figsize=(12, 10))

    image = ax.imshow(matrix, interpolation="nearest", aspect="auto")
    fig.colorbar(image, ax=ax, label="Number of predictions")

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted action",
        ylabel="Actual action",
        title="UCF101 Action Recognition - Confusion Matrix"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=90,
        ha="right",
        fontsize=8
    )
    plt.setp(ax.get_yticklabels(), fontsize=8)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j] > 0:
                ax.text(
                    j, i, str(matrix[i, j]),
                    ha="center", va="center", fontsize=8
                )

    fig.tight_layout()

    output_path = "outputs/confusion_matrix.png"
    fig.savefig(output_path, dpi=150)

    print("Saved confusion matrix:", os.path.abspath(output_path))
    plt.show()


if __name__ == "__main__":
    main()
