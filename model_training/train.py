import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

from dsp.features import extract_mel_features


# Define Classifier Model
class AudioDeepfakeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.classifier(x)


def extract_features(audio_path):
    try:
        return extract_mel_features(audio_path)
    except Exception as e:
        print(f"Error reading {audio_path}: {e}")
        return np.zeros(384, dtype=np.float32)


class AudioDataset(Dataset):
    def __init__(self, real_dir, fake_dir):
        self.samples = []

        # Real samples label = 0.0
        if os.path.exists(real_dir):
            for ext in ['*.wav', '*.mp3', '*.flac']:
                for filepath in glob.glob(os.path.join(real_dir, ext)):
                    self.samples.append((filepath, 0.0))

        # Fake samples label = 1.0
        if os.path.exists(fake_dir):
            for ext in ['*.wav', '*.mp3', '*.flac']:
                for filepath in glob.glob(os.path.join(fake_dir, ext)):
                    self.samples.append((filepath, 1.0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        feat = extract_features(filepath)

        return (
            torch.tensor(feat, dtype=torch.float32),
            torch.tensor([label], dtype=torch.float32)
        )


def train(
    real_dir="data/real",
    fake_dir="data/fake",
    epochs=20,
    batch_size=32,
    lr=1e-3,
    save_path="models/deepfake_classifier_clean.pt"
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = AudioDataset(real_dir, fake_dir)

    if len(dataset) == 0:
        print(
            f"No audio samples found in '{real_dir}' or '{fake_dir}'. "
            "Place .wav/.mp3/.flac files in these folders to train."
        )
        return

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    model = AudioDeepfakeClassifier().to(device)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()

    print(
        f"Starting training on {len(dataset)} samples "
        f"for {epochs} epochs..."
    )

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        correct = 0
        total = 0

        for feats, labels in loader:
            feats = feats.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(feats)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

            preds = (outputs > 0.5).float()

            correct += (preds == labels).sum().item()
            total += len(labels)

        epoch_loss = total_loss / total
        acc = correct / total

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"- Loss: {epoch_loss:.4f} "
            f"- Accuracy: {acc * 100:.2f}%"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    torch.save(
        model.classifier.state_dict(),
        save_path
    )

    print(
        f"✅ Trained weights saved successfully to "
        f"'{save_path}'!"
    )


if __name__ == "__main__":
    train()