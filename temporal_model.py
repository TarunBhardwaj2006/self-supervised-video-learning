import torch
import torch.nn as nn

from self_supervised_model import FrameEncoder


class TemporalVideoEncoder(nn.Module):
    """
    Extracts frame-level features with a CNN and models
    temporal relationships using a GRU.

    Input shape:  (batch_size, num_frames, 3, height, width)
    Output shape: (batch_size, num_frames, hidden_dim)
    """

    def __init__(
        self,
        feature_dim=128,
        hidden_dim=128,
        num_layers=1
    ):
        super().__init__()

        self.frame_encoder = FrameEncoder(
            feature_dim=feature_dim
        )

        self.temporal_encoder = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.video_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_dim)
        )

    def forward(self, video):
        """
        video: (B, T, C, H, W)
        """

        batch_size, num_frames, channels, height, width = (
            video.shape
        )

        # Combine batch and time dimensions so that the CNN
        # processes every frame using the same encoder.
        frames = video.reshape(
            batch_size * num_frames,
            channels,
            height,
            width
        )

        # Extract visual features. The projection head is not
        # needed for this temporal representation.
        frame_features, _ = self.frame_encoder(frames)

        # Restore the sequence dimension.
        frame_features = frame_features.reshape(
            batch_size,
            num_frames,
            -1
        )

        # Learn relationships across the frame sequence.
        temporal_features, _ = self.temporal_encoder(
            frame_features
        )

        # Use the final time-step representation for the video.
        video_features = temporal_features[:, -1, :]

        # Produce the final video-level representation.
        video_embeddings = self.video_projection(
            video_features
        )

        return video_embeddings


if __name__ == "__main__":
    model = TemporalVideoEncoder()

    dummy_video = torch.randn(2, 8, 3, 112, 112)

    with torch.no_grad():
        output = model(dummy_video)

    print("Input video shape:", dummy_video.shape)
    print("Output representation shape:", output.shape)
    print("Temporal model created successfully!")
