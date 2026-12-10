"""Dataset wrappers that keep each sample's original index, and the splitting of datasets."""
import warnings
import torch
from torch.utils.data import Dataset, ConcatDataset, Subset
from torchvision import transforms
from typing import List, Sequence, Any, Optional, Union
import numpy as np
from collections import defaultdict
from collections.abc import Mapping


def _unpack_item(item):
    """Safely unpacks standard (x, y), unsupervised (x,), or already tracked tuples."""
    if isinstance(item, (tuple, list)):
        if len(item) == 1:
            return item[0], None
        elif len(item) >= 2:
            return item[0], item[1]
    return item, None

class IndexTrackingMixin:
    """The original-index tracking of the dataset wrappers.

    Each wrapper yields its samples as (x, y, original index, position), and keeps original_indices, its
    samples' original indices in order, and _orig_to_local, the position of each.
    """
    def get_indices(self, mode: str = 'original', to_torch: bool = False):
        """Return the samples' original indices (mode 'original') or positions ('current'), as a list or a tensor."""
        if mode == 'current':
            indices = self.get_current_current_indices()
        elif mode == 'original':
            indices = self.get_current_original_indices()
        else:
            raise ValueError("Invalid mode. Use 'current' or 'original'.")
        return torch.as_tensor(indices, dtype=torch.long) if to_torch else indices

    def get_all_targets(self, to_torch: bool = False):
        """Return labels in this wrapper's current sample order.

        As a tensor, they are read from the label lists of the datasets beneath, when those keep one, without loading
        the samples (see stored_labels).
        """
        stored = stored_labels(self) if to_torch else None
        targets = stored if stored is not None else [self[index][1] for index in range(len(self))]
        if not to_torch:
            return targets
        if not targets:
            return torch.empty(0)
        if all(torch.is_tensor(target) for target in targets):
            return torch.stack(targets)
        return torch.as_tensor(targets)

    def get_current_original_indices(self) -> List[int]:
        """Return the original indices of this dataset's samples, in order."""
        return list(self.original_indices)
    
    def position_of(self, original_index: int) -> int:
        """Return the position in this dataset layer of the sample with this original index."""
        try:
            return self._orig_to_local[int(original_index)]
        except KeyError:
            raise KeyError(f"{type(self).__name__} has no sample with original index {original_index}") from None

    def get_current_current_indices(self) -> List[int]:
        """Return the samples' positions, 0 to len(self) - 1."""
        return list(range(len(self)))

    def get_root_original_indices(self) -> List[int]:
        """Return the original indices of the innermost tracked dataset beneath this one, e.g. the merged dataset."""
        current = self
        # Keep digging into the wrapped datasets as long as they also track indices
        while hasattr(current, 'dataset') and hasattr(current.dataset, 'original_indices'):
            current = current.dataset
            
        return list(current.original_indices)
    

def _inherited_original_indices(dataset: Dataset) -> Optional[List[int]]:
    """Original indices carried by `dataset`, or through torch Subset/ConcatDataset by the datasets it wraps; None for raw data."""
    if hasattr(dataset, 'original_indices'):
        return list(dataset.original_indices)
    if isinstance(dataset, Subset):
        parent_indices = _inherited_original_indices(dataset.dataset)
        return None if parent_indices is None else [parent_indices[int(i)] for i in dataset.indices]
    if isinstance(dataset, ConcatDataset):
        parts = [_inherited_original_indices(part) for part in dataset.datasets]
        if all(part is None for part in parts):
            return None
        if any(part is None for part in parts):
            raise ValueError("ConcatDataset mixes datasets with and without tracked original indices.")
        return [orig for part in parts for orig in part]
    return None


# Notice we inherit from Dataset AND IndexTrackingMixin
class IndexedDataset(Dataset, IndexTrackingMixin):
    """Gives a dataset original indices: those given, those of the datasets it wraps, or its positions."""
    def __init__(self, dataset: Dataset, original_indices: List[int] = None):
        """Wrap dataset, with original_indices if given, else those it carries (also through torch's Subset or
        ConcatDataset), else its positions.
        """
        self.dataset = dataset
        if original_indices is not None:
            self.original_indices = original_indices
        else:
            inherited = _inherited_original_indices(dataset)
            if inherited is None:
                # Fresh indices are only safe for raw data. A wrapper whose items already carry an original index
                # (x, y, orig_idx, ...) but that does not expose them would give its samples a second, different index.
                first = dataset[0] if len(dataset) > 0 else None
                if isinstance(first, (tuple, list)) and len(first) >= 3:
                    raise ValueError(
                        f"{type(dataset).__name__} yields tracked samples (x, y, orig_idx, ...) but does not expose "
                        f"'original_indices'; build it with SubsampledDataset/MergedDataset instead."
                    )
                inherited = list(range(len(dataset)))
            self.original_indices = inherited
        self._orig_to_local = {orig: local for local, orig in enumerate(self.original_indices)}

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.dataset)

    def __getitem__(self, idx: int):
        """Return sample idx as (x, y, original index, idx)."""
        item = self.dataset[idx]
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            x, y, orig_idx = item[0], item[1], item[2]
        else:
            x, y = _unpack_item(item)
            orig_idx = self.original_indices[idx]
        return x, y, orig_idx, idx


class MergedDataset(Dataset, IndexTrackingMixin):
    """Concatenates datasets and their original indices; raw datasets are numbered one after the other.

    A sample whose original index is already present is left out, with a warning.
    """
    def __init__(self, *datasets: Dataset):
        """Merge the datasets, which must all be tracked or all be raw."""
        if not datasets:
            raise ValueError("At least one dataset must be provided to MergedDataset.")

        # 1. Check for uniformity: all or nothing
        has_indices = [hasattr(ds, 'original_indices') for ds in datasets]
        
        if any(has_indices) and not all(has_indices):
            raise ValueError(
                "Mixed datasets detected! You must provide either ALL datasets with "
                "'original_indices' tracked, or ALL raw datasets. Mixing is not allowed."
            )

        tracked_datasets = []

        # 2. Scenario A: NONE of the datasets have tracking (Raw Datasets)
        if not any(has_indices):
            current_offset = 0
            for ds in datasets:
                new_indices = list(range(current_offset, current_offset + len(ds)))
                tracked_ds = IndexedDataset(ds, original_indices=new_indices)
                tracked_datasets.append(tracked_ds)
                current_offset += len(ds)

        # 3. Scenario B: ALL of the datasets have tracking
        else:
            tracked_datasets = list(datasets)

        # Build the underlying concatenation (contains duplicates)
        self.concat_dataset = ConcatDataset(tracked_datasets)
        
        # 4. Deduplicate Original Indices and map valid ConcatDataset targets
        self.original_indices = []
        self.kept_concat_indices = []
        seen_indices = set()
        duplicates_found = 0
        
        current_concat_idx = 0
        for ds in tracked_datasets:
            for orig_idx in ds.original_indices:
                if orig_idx not in seen_indices:
                    # First time seeing this sample! Keep it.
                    seen_indices.add(orig_idx)
                    self.original_indices.append(orig_idx)
                    self.kept_concat_indices.append(current_concat_idx)
                else:
                    # It's a duplicate! We skip appending it to our kept lists.
                    duplicates_found += 1
                
                # We must advance the concat index regardless, so it stays in sync 
                # with the underlying ConcatDataset
                current_concat_idx += 1
                
        # 5. Issue Warning if necessary
        if duplicates_found > 0:
            warnings.warn(
                f"\nMergedDataset Warning: {duplicates_found} overlapping sample(s) "
                f"detected and deduplicated.\nOnly the first occurrence of each "
                f"overlapping original index was kept."
            )

        # 6. Create the lookup dictionary mapping global -> local merged index
        self._orig_to_local = {orig: local for local, orig in enumerate(self.original_indices)}

    def __len__(self) -> int:
        """Return the number of samples."""
        # The true length is now the number of unique samples
        return len(self.kept_concat_indices)

    def __getitem__(self, idx: int):
        """Return sample idx as (x, y, original index, idx)."""
        # Route the local idx through our filter array to get the correct item
        # from the underlying ConcatDataset
        concat_idx = self.kept_concat_indices[idx]
        item = self.concat_dataset[concat_idx]
        
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            x, y, orig_idx = item[0], item[1], item[2]
        else:
            x, y = _unpack_item(item)
            orig_idx = self.original_indices[idx]
            
        return x, y, orig_idx, idx


class SubsampledDataset(Dataset, IndexTrackingMixin):
    """The samples of a dataset with the given original indices, in that order."""
    def __init__(self, dataset: Dataset, original_indices: Sequence[int], strict: bool = True):
        """Take the samples of dataset with these original indices: strict raises if one is missing, otherwise
        the missing ones are left out.
        """
        if not hasattr(dataset, '_orig_to_local'):
            dataset = IndexedDataset(dataset)
        self.dataset = dataset
        self.original_indices = [int(i) for i in original_indices]
        self.local_to_parent_local = []
        
        missing = []
        for orig_idx in self.original_indices:
            if orig_idx in self.dataset._orig_to_local:
                self.local_to_parent_local.append(self.dataset._orig_to_local[orig_idx])
            else:
                missing.append(orig_idx)
                
        if strict and missing:
            raise ValueError(f"Missing {len(missing)} original indices. First 10: {missing[:10]}")
        if not strict:
            self.original_indices = [i for i in self.original_indices if i not in missing]

        self._orig_to_local = {orig: local for local, orig in enumerate(self.original_indices)}

    @classmethod
    def from_positions(cls, dataset: Dataset, positions: Sequence[int], strict: bool = True) -> 'SubsampledDataset':
        """Subsample by positions in `dataset` (its local indices) instead of by original indices."""
        if not hasattr(dataset, 'original_indices'):
            dataset = IndexedDataset(dataset)
        return cls(dataset, [dataset.original_indices[int(position)] for position in positions], strict=strict)

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.local_to_parent_local)

    def __getitem__(self, idx: int):
        """Return sample idx as (x, y, original index, idx)."""
        # We only take the first 3 items from the parent, dropping the parent's `idx`.
        # Then we append our own `idx`.
        x, y, orig_idx, _ = self.dataset[self.local_to_parent_local[idx]]
        return x, y, orig_idx, idx


class ConstantLabelDataset(Dataset, IndexTrackingMixin):
    """A dataset whose samples all have the same label, e.g. 1 for members."""
    def __init__(self, dataset: Dataset, constant_label: Any):
        """Wrap dataset, with constant_label as the label of every sample."""
        if not hasattr(dataset, 'original_indices'):
            dataset = IndexedDataset(dataset)
        self.dataset = dataset
        self.constant_label = constant_label
        self.original_indices = self.dataset.original_indices
        self._orig_to_local = self.dataset._orig_to_local

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.dataset)

    def __getitem__(self, idx: int):
        """Return sample idx as (x, y, original index, idx)."""
        item = self.dataset[idx]
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            x, _, orig_idx = item[0], item[1], item[2]
        else:
            x, _ = _unpack_item(item)
            orig_idx = self.original_indices[idx]
        return x, self.constant_label, orig_idx, idx


class TargetOverrideDataset(Dataset, IndexTrackingMixin):
    """Preserve samples and tracked indices while replacing their targets."""
    def __init__(self, dataset: Dataset, targets):
        """Wrap dataset, with targets[i] as the label of sample i."""
        if len(dataset) != len(targets):
            raise ValueError(
                f"Expected one target per sample, got {len(targets)} targets for {len(dataset)} samples."
            )
        if not hasattr(dataset, 'original_indices'):
            dataset = IndexedDataset(dataset)
        self.dataset = dataset
        self.targets = targets
        self.original_indices = list(dataset.original_indices)
        self._orig_to_local = dict(dataset._orig_to_local)

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.dataset)

    def __getitem__(self, idx: int):
        """Return sample idx as (x, y, original index, idx)."""
        item = self.dataset[idx]
        x = item[0]
        orig_idx = item[2] if isinstance(item, (tuple, list)) and len(item) >= 3 else self.original_indices[idx]
        return x, self.targets[idx], orig_idx, idx


def get_dataset_transform(dataset: Dataset):
    """Find the input transform beneath tracking/concatenation wrappers."""
    transform = getattr(dataset, '__dict__', {}).get('transform')
    if transform is not None:
        return transform

    for attribute in ('dataset', 'base_dataset'):
        wrapped = getattr(dataset, attribute, None)
        if wrapped is not None and wrapped is not dataset:
            transform = get_dataset_transform(wrapped)
            if transform is not None:
                return transform

    concat_dataset = getattr(dataset, 'concat_dataset', None)
    if concat_dataset is not None:
        for wrapped in concat_dataset.datasets:
            transform = get_dataset_transform(wrapped)
            if transform is not None:
                return transform
    return None
    

class AugmentWrappedDataset(Dataset, IndexTrackingMixin):
    """Wraps a dataset to apply additional transformations."""
    def __init__(self, base_dataset: Dataset, extra_transform: transforms.Compose = None):
        """Wrap base_dataset, applying extra_transform to each input as it is read."""
        self.base_dataset = base_dataset
        self.extra_transform = extra_transform
        assert hasattr(base_dataset, 'original_indices'), "Base dataset must have 'original_indices' for tracking original indices in this project!"
        self.original_indices = self.base_dataset.original_indices
        assert hasattr(base_dataset, '_orig_to_local'), "Base dataset must have '_orig_to_local' mapping for tracking original indices in this project!"
        self._orig_to_local = self.base_dataset._orig_to_local

    def __len__(self):
        """Return the number of samples."""
        return len(self.base_dataset)

    def __getitem__(self, idx):
        """Return sample idx as (x, y, original index, idx), x transformed."""
        item = self.base_dataset[idx]
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            x, y, orig_idx = item[0], item[1], item[2]
        else:
            x, y = _unpack_item(item)
            orig_idx = self.original_indices[idx]        
        # 2. Apply the delayed transformations
        if self.extra_transform:
            x = self.extra_transform(x)
            
        return x, y, orig_idx, idx


def stored_labels(dataset: Dataset) -> Optional[list]:
    """Return the labels of dataset's samples, in order, from the label lists that the datasets beneath keep (e.g.
    CIFAR-10's targets, or the class of each image file), without loading any sample; None if one of them keeps none.

    Reading a label this way gives the same value as reading the sample: an image dataset reads the label from its
    list, and opens the file only for the pixels.
    """
    if isinstance(dataset, ConstantLabelDataset):
        return [dataset.constant_label] * len(dataset)
    if isinstance(dataset, TargetOverrideDataset):
        return list(dataset.targets)
    if isinstance(dataset, MergedDataset):
        parts = [stored_labels(part) for part in dataset.concat_dataset.datasets]
        if any(part is None for part in parts):
            return None
        concatenated = [label for part in parts for label in part]
        return [concatenated[i] for i in dataset.kept_concat_indices]
    if isinstance(dataset, SubsampledDataset):
        parent = stored_labels(dataset.dataset)
        return None if parent is None else [parent[i] for i in dataset.local_to_parent_local]
    if isinstance(dataset, IndexedDataset):
        return stored_labels(dataset.dataset)
    if isinstance(dataset, AugmentWrappedDataset):
        return stored_labels(dataset.base_dataset)
    if isinstance(dataset, Subset):
        parent = stored_labels(dataset.dataset)
        return None if parent is None else [parent[int(i)] for i in dataset.indices]
    if isinstance(dataset, ConcatDataset):
        parts = [stored_labels(part) for part in dataset.datasets]
        return None if any(part is None for part in parts) else [label for part in parts for label in part]
    # A dataset of raw samples: its own label list, unless a target transform changes the labels it yields.
    if getattr(dataset, 'target_transform', None) is not None:
        return None
    for attribute in ('targets', 'labels'):
        labels = getattr(dataset, attribute, None)
        if labels is not None and len(labels) == len(dataset):
            return list(labels)
    return None


class MultiDatasets():
    """Named datasets, e.g. the 'train', 'val' and 'test' sets, with the dataset's info: its input size,
    channels and classes.
    """
    def __init__(self, datasets: list[Dataset] = None, ids: list[str] = None, info: dict = None):
        """Hold the datasets under their ids, given together, and the info."""
        if (datasets is None) != (ids is None):
            raise ValueError('MultiDatasets takes the datasets and their ids together, or neither.')
        if datasets is not None and ids is not None:
            assert len(datasets) == len(ids)
            self.datasets = {ids[i]: datasets[i] for i in range(len(datasets))}
        elif datasets is None and ids is None:
            self.datasets = {}
        if info is not None:
            self.info = info
        
    def add(self, dataset: Dataset, id: str):
        """Add the dataset under id, or replace the one there."""
        self.datasets[id] = dataset

    def update(self, dataset: Dataset, id: str):
        """Replace the dataset under an existing id."""
        if id in self.datasets.keys():
            self.datasets[id] = dataset
        else:
            raise KeyError(f"ID '{id}' not in datasets managed by {self}! Use add() to add new datasets.")
    
    def remove(self, id: str):
        """Remove the dataset under id."""
        self.datasets.pop(id)
    
    def get(self, id: str):
        """Return the dataset under id."""
        if id in self.datasets.keys():
            return self.datasets[id]
        else:
            raise KeyError(f"ID '{id}' not in datasets managed by {self}!")
        
    def n_splits(self):
        """Return the number of datasets."""
        return len(self.datasets.keys())
    
    def get_ids(self):
        """Return the datasets' ids."""
        return list(self.datasets.keys())
    
    def add_info(self, info: dict):
        """Set the dataset's info: its input size, channels and classes."""
        self.info = info

    def get_info(self):
        """Return the dataset's info."""
        return self.info
    
    def wrap(self, wrapper_class, **kwargs):
        """Wrap every dataset in wrapper_class, with the given keyword arguments."""
        for id in self.datasets.keys():
            self.datasets[id] = wrapper_class(self.datasets[id], **kwargs)


class DatasetSplitter:
    """Splits a tracked dataset into SubsampledDatasets: stratified by class, or by a score."""
    @staticmethod
    def _proportions_to_counts(total_len: int, proportions: Sequence[float], normalize: bool = True) -> List[int]:
        """Converts proportions (e.g., [0.2, 0.8]) to absolute counts. With normalize=False, the proportions are
        fractions of total_len as given, not rescaled to add up to 1, and the last chunk takes the remainder."""
        proportions = np.array(proportions)
        if normalize:
            proportions = proportions / np.sum(proportions)
        counts = np.floor(proportions * total_len).astype(int)
        counts[-1] = total_len - counts[:-1].sum() # Add remainder to last chunk
        return counts.tolist()

    @staticmethod
    def split_stratified(dataset, proportions: Sequence[float], seed: int = 42, normalize: bool = True):
        """
        Splits into chunks while maintaining class balance.
        Reads the labels from the label lists of the datasets beneath (see stored_labels), or else from the dataset's
        (x, y, orig_idx, curr_idx) tuples.
        With normalize=False, each proportion is a fraction of each class as given (see _proportions_to_counts).
        """
        np.random.seed(seed)
        
        # 1. Extract the labels: from the label lists of the datasets beneath, or else by reading each sample
        labels = stored_labels(dataset)
        if labels is None:
            labels = [dataset[local_idx][1] for local_idx in range(len(dataset))]
        label_to_indices = defaultdict(list)
        for local_idx, y in enumerate(labels):
            # If the label is a tensor (e.g., tensor(1)), convert to a python int/float
            if hasattr(y, 'item'):
                y = y.item()
                
            label_to_indices[y].append(local_idx)
            
        chunk_local_indices = [[] for _ in proportions]
        
        # 2. Distribute indices of each class across the chunks
        for label, indices in label_to_indices.items():
            np.random.shuffle(indices)
            counts = DatasetSplitter._proportions_to_counts(len(indices), proportions, normalize=normalize)
            
            start = 0
            for i, count in enumerate(counts):
                chunk_local_indices[i].extend(indices[start : start + count])
                start += count
                
        # 3. Shuffle within the chunks and map to original indices
        chunks = []
        for local_idxs in chunk_local_indices:
            np.random.shuffle(local_idxs)
            orig_idxs = [dataset.original_indices[idx] for idx in local_idxs]
            chunks.append(SubsampledDataset(dataset, orig_idxs))
            
        return chunks

    @staticmethod
    def split_by_metric(dataset, metrics: Union[Sequence[float], Mapping[int, float]], proportions: Sequence[float], strategy: str = 'contiguous', seed: int = 42):
        """
        Splits dataset based on a metric (e.g., memorization scores).
        metrics: one score per sample in dataset order, or a {original index: score} map (e.g. precomputed scores),
        aligned to the samples through dataset.original_indices.
        strategy="contiguous": Chunk 1 gets top scores, chunk 2 gets next, etc.
        strategy="balanced": All chunks get a similar distribution/histogram of scores.
        """
        if isinstance(metrics, Mapping):
            missing = [orig for orig in dataset.original_indices if orig not in metrics]
            if missing:
                raise ValueError(f"No metric for {len(missing)} samples. First 10 original indices: {missing[:10]}")
            metrics = [metrics[orig] for orig in dataset.original_indices]
        elif len(metrics) != len(dataset):
            raise ValueError(f"Expected one metric per sample, got {len(metrics)} metrics for {len(dataset)} samples.")
        np.random.seed(seed)
        metrics = np.array(metrics)
        sorted_local_indices = np.argsort(metrics)[::-1] # Descending order (High mem first)
        
        chunk_local_indices = [[] for _ in proportions]
        counts = DatasetSplitter._proportions_to_counts(len(dataset), proportions)
        
        if strategy == 'contiguous':
            # E.g., Chunk 1: Highest mem, Chunk 2: Medium mem, Chunk 3: Lowest mem
            start = 0
            for i, count in enumerate(counts):
                chunk_local_indices[i] = sorted_local_indices[start : start + count].tolist()
                start += count
                
        elif strategy == 'balanced':
            # Group into small buckets based on score, and distribute evenly among chunks
            # so every chunk gets a slice of high, medium, and low memorization scores.
            start = 0
            # We bucket the sorted indices. Number of buckets = total items / sum of smallest common denominator, 
            # but a simpler way is to split the sorted array into many tiny stratified segments.
            n_chunks = len(proportions)
            for start_idx in range(0, len(sorted_local_indices), n_chunks):
                bucket = sorted_local_indices[start_idx : start_idx + n_chunks]
                np.random.shuffle(bucket) # Shuffle within the bucket to avoid strict deterministic patterns
                for i, idx in enumerate(bucket):
                    # Assign to chunk i if it hasn't exceeded its count
                    # Fallback assignment logic to respect proportions
                    target_chunk = i % n_chunks
                    while len(chunk_local_indices[target_chunk]) >= counts[target_chunk]:
                        target_chunk = (target_chunk + 1) % n_chunks
                    chunk_local_indices[target_chunk].append(idx)
                    
        else:
            raise ValueError("strategy must be 'contiguous' or 'balanced'")

        # Map to original indices and create datasets
        chunks = []
        for local_idxs in chunk_local_indices:
            np.random.shuffle(local_idxs) # Shuffle so subsequent training isn't monotonically sorted
            orig_idxs = [dataset.original_indices[idx] for idx in local_idxs]
            chunks.append(SubsampledDataset(dataset, orig_idxs))
            
        return chunks
