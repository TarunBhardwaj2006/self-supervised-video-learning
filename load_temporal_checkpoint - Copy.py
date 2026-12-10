import torch

from temporal_model import TemporalVideoEncoder

CHECKPOINT_PATH = "checkpoints/self_supervised_encoder.pth"

DEVICE = torch.device("cpu")

# Create the temporal model.
model = TemporalVideoEncoder().to(DEVICE)

# Load the previously trained CNN checkpoint.
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Load the checkpoint into the CNN component.
model.frame_encoder.load_state_dict(checkpoint)

# Freeze CNN weights for the initial experiment.
for parameter in model.frame_encoder.parameters():
    parameter.requires_grad = False

# Keep the CNN in evaluation mode.
model.frame_encoder.eval()

# The GRU and video projection remain trainable.
trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("Checkpoint loaded successfully!")
print("CNN weights frozen:", all(
    not parameter.requires_grad
    for parameter in model.frame_encoder.parameters()
))
print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)

# Verify that a video sequence produces a representation.
dummy_video = torch.randn(2, 8, 3, 112, 112)

with torch.no_grad():
    output = model(dummy_video)

print("Input shape:", dummy_video.shape)
print("Output shape:", output.shape)
print("Temporal model is ready!")
