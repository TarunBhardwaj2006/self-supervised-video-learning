import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameEncoder(nn.Module):

    def __init__(self, feature_dim=128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        self.projection = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, feature_dim)
        )

    def forward(self, x):
        features = self.encoder(x)
        embeddings = self.projection(features)

        return features, embeddings


def contrastive_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    batch_size = z1.size(0)

    representations = torch.cat([z1, z2], dim=0)

    similarity = torch.matmul(
        representations, representations.T
    ) / temperature

    mask = torch.eye(
        2 * batch_size,
        dtype=torch.bool,
        device=similarity.device
    )

    similarity = similarity.masked_fill(mask, -1e9)

    targets = torch.cat([
        torch.arange(batch_size, 2 * batch_size),
        torch.arange(0, batch_size)
    ]).to(similarity.device)

    return F.cross_entropy(similarity, targets)


if __name__ == "__main__":
    model = FrameEncoder(feature_dim=128)

    sample_frames = torch.rand(4, 3, 112, 112)

    features, embeddings = model(sample_frames)

    print("Model initialized successfully!")
    print("Input shape:", tuple(sample_frames.shape))
    print("Feature shape:", tuple(features.shape))
    print("Embedding shape:", tuple(embeddings.shape))

    loss = contrastive_loss(embeddings[:2], embeddings[2:])

    print("Test contrastive loss:", round(loss.item(), 4))
