"""Subclass synthetic: Gaussian classes, each with rare subclasses shifted away from its centre."""
from typing import Optional, Union
import math
import numpy as np
import torch
from torch.utils.data import Dataset


class SubclassSynthetic(Dataset):
    """n_classes Gaussian classes, each with n_subclasses rare subclasses shifted away from its centre.

    The classes are centred on the integers around 0 (-1 and +1 for two classes), and their labels number them from 0
    in that order. A sample of a class comes from its k-th rare subclass with probability subclasses_p[k], and from
    the main group otherwise. Its features are Gaussian around the class's centre, shifted for the k-th subclass by
    subclasses_distances[k] times the k-th of the nonzero integers around 0 (-1 and +1 for two subclasses), with
    standard deviation subclasses_noises[k] (signal_noise for the main group). The rare subclasses form a long
    tail that a model has to memorize; subclass records each sample's, n_subclasses for the main group.

    The samples are drawn from a generator of their own, seeded with seed: the same settings and seed always give the
    same samples, and another seed another dataset. With train set, the dataset is the first share train_share of the
    samples (train=True) or the rest (train=False); otherwise all of them.
    """
    def __init__(self, n_samples: int = 400, sample_dimension: int = 50, n_classes: int = 2, signal_noise: float = 0.5,
                 n_subclasses: int = 2, subclasses_p: Union[float, tuple[float]] = 0.1,
                 subclasses_noises: Union[float, tuple[float]] = 0.5,
                 subclasses_distances: Union[float, tuple[float]] = 0.2, seed: int = 0, train: Optional[bool] = None,
                 train_share: float = 0.8):
        """Generate the samples (see the class), and keep those of the split."""
        self.n_samples = n_samples
        self.sample_dimension = sample_dimension
        self.n_classes = n_classes
        if n_classes%2 == 0:
            self.classes = [item for item in range(-int(n_classes/2), int(n_classes/2)+1, 1) if item != 0]
        else:
            self.classes = [item for item in range(-math.floor(n_classes/2), math.floor(n_classes/2)+1, 1)]
        if isinstance(subclasses_p, float):
            subclasses_p = [subclasses_p for _ in range(n_subclasses)]
        if isinstance(subclasses_noises, float):
            subclasses_noises = [subclasses_noises for _ in range(n_subclasses)]
        if isinstance(subclasses_distances, float):
            subclasses_distances = [subclasses_distances for _ in range(n_subclasses)]
        subclasses_p, subclasses_noises = list(subclasses_p), list(subclasses_noises)
        subclasses_distances = list(subclasses_distances)
        assert n_subclasses == len(subclasses_p) == len(subclasses_noises) == len(subclasses_distances)
        assert all(subclass_p < 1 for subclass_p in subclasses_p)
        assert sum(subclasses_p) < 1
        self.signal_noise = signal_noise
        self.n_subclasses = n_subclasses
        self.all_subclasses_p = subclasses_p + [1-sum(subclasses_p)]
        self.all_subclasses_noises = subclasses_noises + [signal_noise]
        self.all_subclasses_distances = subclasses_distances + [0.]
        if n_subclasses%2 == 0:
            self.all_subclasses_distance_multipliers = [item for item in range(-int(n_subclasses/2),
                                                                               int(n_subclasses/2)+1, 1)
                                                        if item != 0] + [0.]
        else:
            self.all_subclasses_distance_multipliers = [item for item in range(-math.ceil(n_subclasses/2),
                                                                               math.floor(n_subclasses/2)+1, 1)
                                                        if item != 0] + [0.]
        self.seed = seed
        self.generate_data()
        if train is not None:
            cut = round(train_share * self.n_samples)
            part = slice(0, cut) if train else slice(cut, None)
            self.data, self.labels, self.subclass = self.data[part], self.labels[part], self.subclass[part]

    def generate_data(self):
        """Draw the samples, their labels and their subclasses."""
        rng = np.random.default_rng(self.seed)
        n = self.n_samples
        class_index = rng.integers(len(self.classes), size=n)
        centre = np.asarray(self.classes, dtype=float)[class_index]
        subclass = rng.choice(self.n_subclasses + 1, size=n, p=self.all_subclasses_p)
        shift = (np.asarray(self.all_subclasses_distance_multipliers, dtype=float)[subclass]
                 * np.asarray(self.all_subclasses_distances, dtype=float)[subclass])
        noise = np.asarray(self.all_subclasses_noises, dtype=float)[subclass]
        x = rng.normal((centre + shift)[:, None], noise[:, None], size=(n, self.sample_dimension))
        self.data = torch.tensor(x, dtype=torch.float32)
        self.labels = torch.tensor(class_index, dtype=torch.long)
        self.subclass = torch.tensor(subclass)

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
