"""A module that keeps the last embedding passing through it."""
import torch.nn as nn


class EmbeddingRecorder(nn.Module):
    """Passes its input through, and keeps it as embedding while recording is on."""
    def __init__(self, record_embedding: bool = False):
        """Build the module, recording from the start if record_embedding."""
        super().__init__()
        self.record_embedding = record_embedding

    def forward(self, x):
        """Return the input, kept as embedding while recording."""
        if self.record_embedding:
            self.embedding = x
        return x

    def __enter__(self):
        """Start recording, for a with block."""
        self.record_embedding = True

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop recording at the end of the with block."""
        self.record_embedding = False