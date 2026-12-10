"""Synthetic: two classes of samples made of a signal patch and noise patches, with a share of the labels flipped."""
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class Synthetic(Dataset):
    """Two classes of samples, each made of n_patches patches: one carries the class, the others are noise.

    A sample of class y in {-1, +1} has a signal patch, signal_mu * y on its first feature and 0 elsewhere, and
    n_patches - 1 patches of Gaussian noise of standard deviation noise, in a random order. Its label is then flipped
    with probability label_flip_p: a flipped sample can only be fitted by memorizing it, and label_flipped records
    which ones are. Labels are 0 for -1 and 1 for +1.

    The samples are drawn from a generator of their own, seeded with seed: the same settings and seed always give the
    same samples, and another seed another dataset. With train set, the dataset is the first share train_share of the
    samples (train=True) or the rest (train=False); otherwise all of them.
    """
    def __init__(self, n_samples: int = 400, sample_dimension: int = 100, n_patches: int = 2, noise: float = 1.,
                 signal_mu: float = 1., label_flip_p: float = 0.1, seed: int = 0, train: Optional[bool] = None,
                 train_share: float = 0.8):
        """Generate the samples (see the class), and keep those of the split."""
        self.n_samples = n_samples
        assert n_patches <= sample_dimension
        assert sample_dimension % n_patches == 0
        self.sample_dimension = sample_dimension
        self.n_patches = n_patches
        self.patch_dimension = int(self.sample_dimension / self.n_patches)

        self.noise = noise
        self.signal_mu = signal_mu
        self.label_flip_p = label_flip_p
        self.seed = seed

        self.generate_data()
        if train is not None:
            cut = round(train_share * self.n_samples)
            part = slice(0, cut) if train else slice(cut, None)
            self.data, self.labels, self.label_flipped = self.data[part], self.labels[part], self.label_flipped[part]

    def generate_data(self):
        """Draw the samples, their labels and which labels are flipped."""
        rng = np.random.default_rng(self.seed)
        n = self.n_samples
        original_y = rng.choice([-1, 1], size=n)
        signal = np.zeros((n, 1, self.patch_dimension))
        signal[:, 0, 0] = self.signal_mu * original_y
        noise = rng.normal(0, self.noise, size=(n, self.n_patches - 1, self.patch_dimension))
        patches = np.concatenate([signal, noise], axis=1)
        # Each sample's patches in a random order of their own.
        order = np.argsort(rng.random((n, self.n_patches)), axis=1)
        patches = np.take_along_axis(patches, order[:, :, None], axis=1)
        flipped = rng.random(n) < self.label_flip_p
        y = np.where(flipped, -original_y, original_y)
        self.data = torch.tensor(patches.reshape(n, self.sample_dimension), dtype=torch.float32)
        self.labels = torch.tensor((y + 1) // 2, dtype=torch.long)
        self.label_flipped = torch.tensor(flipped)

    def __len__(self):
        """Return the number of samples."""
        return len(self.labels)

    def __getitem__(self, idx):
        """Return sample idx and its label."""
        return self.data[idx], self.labels[idx]

    @property
    def input_dimension(self):
        """Return the number of features of a sample."""
        return self.sample_dimension

    @property
    def num_patches(self):
        """Return the number of patches of a sample."""
        return self.n_patches
