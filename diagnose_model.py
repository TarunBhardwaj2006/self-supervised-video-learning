from pathlib import Path
import torch

from self_supervised_model import FrameEncoder

checkpoint_path = Path("checkpoints/self_supervised_encoder.pth")

if not checkpoint_path.exists():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

device = torch.device("cpu")

model = FrameEncoder(feature_dim=128).to(device)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("Trained encoder loaded successfully.")

sample = torch.rand(4, 3, 112, 112)

with torch.no_grad():
    features, embeddings = model(sample)

print("\nRepresentation diagnostics")
print("-" * 40)
print("Input shape:", tuple(sample.shape))
print("Feature shape:", tuple(features.shape))
print("Embedding shape:", tuple(embeddings.shape))

print("\nFeature statistics")
print("Mean:", round(features.mean().item(), 6))
print("Std:", round(features.std().item(), 6))
print("Min:", round(features.min().item(), 6))
print("Max:", round(features.max().item(), 6))

print("\nEmbedding statistics")
print("Mean:", round(embeddings.mean().item(), 6))
print("Std:", round(embeddings.std().item(), 6))
print("Min:", round(embeddings.min().item(), 6))
print("Max:", round(embeddings.max().item(), 6))

normalized_embeddings = torch.nn.functional.normalize(
    embeddings, dim=1
)

similarity = normalized_embeddings @ normalized_embeddings.T

print("\nCosine similarity matrix:")
print(similarity.round(decimals=3))

print("\nDiagnostics completed.")
