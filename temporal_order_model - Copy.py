import torch
import torch.nn as nn

from self_supervised_model import FrameEncoder


class TemporalOrderModel(nn.Module):
    """
    Self-supervised temporal order prediction model.

    Input:
        video: (batch_size, num_frames, 3, height, width)

    Output:
        logits: (batch_size, 2)

    Classes:
        0 = Original temporal order
        1 = Shuffled temporal order
    """

    def __init__(
        self,
        feature_dim=128,
        hidden_dim=128,
        num_layers=1
    ):
        super().__init__()

        # Extract visual features from individual frames.
        self.frame_encoder = FrameEncoder(
            feature_dim=feature_dim
        )

        # Learn relationships between consecutive frame features.
        self.temporal_encoder = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        # Predict whether the frame sequence is original or shuffled.
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, 2)
        )

    def forward(self, video):
        batch_size, num_frames, channels, height, width = (
            video.shape
        )

        # Combine the batch and frame dimensions.
        frames = video.reshape(
            batch_size * num_frames,
            channels,
            height,
            width
        )

        # Extract a feature vector for every frame.
        frame_features, _ = self.frame_encoder(frames)

        # Restore the temporal sequence dimension.
        frame_features = frame_features.reshape(
            batch_size,
            num_frames,
            -1
        )

        # Process the sequence with a GRU.
        _, hidden = self.temporal_encoder(frame_features)

        # Use the final GRU hidden state.
        sequence_features = hidden[-1]

        # Predict original versus shuffled.
        logits = self.classifier(sequence_features)

        return logits


if __name__ == "__main__":
    torch.manual_seed(42)

    model = TemporalOrderModel()

    dummy_video = torch.randn(
        2, 4, 3, 112, 112
    )

    with torch.no_grad():
        output = model(dummy_video)

    print("Input video shape:", dummy_video.shape)
    print("Output shape:", output.shape)
    print("Number of classes:", output.shape[1])
    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("Temporal order model created successfully!")
