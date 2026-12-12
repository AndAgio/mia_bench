"""The shadow datasets: which of the attacker's samples, and of the auditing and calibration samples, each
shadow model trains on.
"""
import math
import os
from typing import Optional, Union
import time
import numpy as np
import copy
import torch
from src.data.helpers import MultiDatasets, MergedDataset, SubsampledDataset, ConstantLabelDataset
from src.mia.helpers.auditing_data_manager import AuditingDatasetManager
from src.mia.helpers.calibration_data_manager import CalibrationDatasetManager
from src.utils.configs import ShadowDataConfigs
from src.utils.log import Loggable, MyLogger
from src.utils.locks import FileLock, replace_atomically
from src.utils.variables import PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS

MAX_SHADOW_DATASETS = 100
MAX_SAMPLES_PER_SHADOW_DATASET = 100000
# Labels of the random streams for the draws made after the shadow datasets, each derived from the seed.
POPULATION_STREAM = 1
OUTSIDE_STREAM = 2

class ShadowDatasetsManager(Loggable):
    """Samples the shadow datasets from the attacker's data, and keeps each as a list of original indices.

    Each holds a share PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS of the attacker's samples, calibration
    samples excluded, drawn with the seed. Offline, no auditing or calibration sample is in any of them;
    online, each is in exactly half of them, rounded down, in place of one of the attacker's samples. The
    lists are stored in cache_folder, the attacker's folder, when it is given.
    """
    def __init__(self,
                attacker_data_distribution: MultiDatasets, 
                auditing_dataset: AuditingDatasetManager,
                shadow_configs: ShadowDataConfigs,
                cache_folder: Optional[Union[str, os.PathLike]] = None,
                calibration_dataset: CalibrationDatasetManager = None,
                logger: MyLogger = None):
        """Sample the shadow datasets, or load them from the cache, and check where the auditing and calibration
        samples are.
        """
        super().__init__(logger=logger)
        assert 'all' in attacker_data_distribution.get_ids(), f"Attacker data distribution should contain a split with id 'all' containing all the data available for the attacker to build shadow datasets from! Found splits with ids {attacker_data_distribution.get_ids()} instead!"
        self.attacker_data_distribution = attacker_data_distribution

        assert shadow_configs.mode in ['online', 'offline']
        self.mode = shadow_configs.mode
        self.shadow_configs = shadow_configs
        assert auditing_dataset is not None
        assert auditing_dataset.get_all_ids() is not None
        assert auditing_dataset.get_all_ids() != []
        self.auditing_indices = auditing_dataset.get_all_ids()
        assert self.auditing_indices == auditing_dataset.get('original').get_indices(mode='original'), f"Auditing indices should match the original auditing dataset indices! Found {self.auditing_indices} and {auditing_dataset.get('original').get_indices(mode='original')} instead!"
        self.auditing_dataset = auditing_dataset
        # The calibration samples are treated like the auditing ones: in no shadow dataset offline, in exactly half
        # online. Unlike them, they come from the attacker's pool, so they are kept out of its other uses too.
        self.calibration_indices = calibration_dataset.get_ids() if calibration_dataset is not None else []
        self.inserted_indices = self.auditing_indices + self.calibration_indices
        self.inserted_set = set(self.inserted_indices)

        n_pool_samples = len(attacker_data_distribution.get('all')) - len(self.calibration_indices)
        n_shadow_samples = math.ceil(n_pool_samples*PERCENTAGE_OF_DATA_TO_USE_FOR_SHADOW_DATASETS)
        n_inserted_samples = len(self.inserted_indices)
        if self.mode == 'online' and n_shadow_samples <= n_inserted_samples:
            raise ValueError(f"Online shadow datasets hold {n_shadow_samples} samples, too few to take in the "
                             f"{n_inserted_samples} auditing and calibration samples: lower --n_auditing_samples or "
                             f"--n_calibration_samples, or give the attacker more data with "
                             f"--attacker_data_split_perc.")
        self.n_samples_per_dataset = n_shadow_samples

        assert 0 < shadow_configs.n_shadow_datasets <= MAX_SHADOW_DATASETS, f"Number of shadow datasets should be between 1 and {MAX_SHADOW_DATASETS}! Found {shadow_configs.n_shadow_datasets} instead!" 
        self.n_shadow_datasets = shadow_configs.n_shadow_datasets

        self.seed = shadow_configs.seed
        self._rng = np.random.default_rng(seed=self.seed)
        # The draws made after the shadow datasets (population samples, samples outside a shadow dataset) have their
        # own generators, derived from the seed and a fixed label, so that they do not depend on whether the shadow
        # datasets were sampled or loaded from the cache, nor on one another.
        self._population_rng = np.random.default_rng([self.seed, POPULATION_STREAM])
        self._outside_rng = np.random.default_rng([self.seed, OUTSIDE_STREAM])

        self.cache_folder = cache_folder

        self.shadow_datasets_map = None
        start = time.time()
        self.logger.print_it(f"Sampling, refining and checking {self.n_shadow_datasets} shadow datasets. This may take a while...")
        self.sample()
        stop = time.time()
        self.logger.print_it('Sampling of {} shadow datasets completed in {:.3f} seconds'.format(self.n_shadow_datasets, stop-start))

    def sample(self):
        """Load the shadow datasets stored in the cache folder, or sample them, and store them there if it is set.

        The cache folder's lock is held meanwhile, so that jobs that start at the same time sample them once.
        """
        if self.cache_folder is None:
            self.load_or_sample(shadow_datasets_path=None)
            return
        with FileLock(os.path.join(self.cache_folder, 'shadow_datasets_map.lock')):
            self.load_or_sample(shadow_datasets_path=os.path.join(self.cache_folder, 'shadow_datasets_map.pt'))

    def load_or_sample(self, shadow_datasets_path: Optional[str]):
        """Load the shadow datasets from the file at shadow_datasets_path if it exists, or sample them and store them
        there (with no path, sample them only)."""
        if shadow_datasets_path is not None and os.path.exists(shadow_datasets_path):
            self.logger.print_it(f"Loading the shadow datasets stored in {shadow_datasets_path}...")
            self.shadow_datasets_map = torch.load(shadow_datasets_path)
            self.logger.print_it(f"Shadow datasets map loaded successfully!")
            assert self.check_in_out_correctness(), f"Something went wrong with shadow dataset sampling!"
            self.logger.print_it(f"Shadow datasets are OK for {self.mode} mode!")
            return
        self.logger.print_it("Sampling the shadow datasets...")
        self._sample()
        if shadow_datasets_path is not None:
            replace_atomically(shadow_datasets_path, lambda path: torch.save(self.shadow_datasets_map, path))
            self.logger.print_it(f"Shadow datasets map sampled and stored successfully to {shadow_datasets_path}!")

    def _sample(self):
        """Sample the shadow datasets; online, put each auditing and calibration sample into half of them, each
        time in place of a random one of the attacker's samples.
        """
        shadow_datasets_indices = self.sample_indices_for_offline_shadow_datasets()
        if self.mode == 'online':
            # Use a set for fast membership checks and avoid rebuilding 'ids' on every small change.
            assert self.n_samples_per_dataset > len(self.inserted_indices), f"Number of samples per shadow dataset should be larger than number of auditing and calibration samples in online mode!"
            in_indices_to_add = copy.deepcopy(self.inserted_indices)
            in_indices_set = set(in_indices_to_add)
            train_len = len(self.attacker_data_distribution.get('all')) # Assuming 'all' contains the combined data of train and test
            s = time.time()
            self.logger.print_it(f"Refining online shadow datasets for all {len(in_indices_to_add)} samples. This may take a while...")
            for _, index_to_add in enumerate(in_indices_to_add):
                n_datasets_to_randomly_sample = math.floor(self.n_shadow_datasets / 2)
                datasets_to_modify = self._rng.choice(np.arange(self.n_shadow_datasets), n_datasets_to_randomly_sample, replace=False).tolist()
                for dataset_to_modify in datasets_to_modify:
                    # Select replacement candidates excluding auditing indices using set membership (O(1)).
                    candidates = shadow_datasets_indices[dataset_to_modify]
                    indices_to_replace_from = [i for i in candidates if i not in in_indices_set]
                    if not indices_to_replace_from:
                        continue
                    # Ensure scalar Python int from numpy choice
                    index_to_substitute = int(self._rng.choice(indices_to_replace_from, 1, replace=False)[0])
                    shadow_datasets_indices[dataset_to_modify].remove(index_to_substitute)
                    shadow_datasets_indices[dataset_to_modify].append(index_to_add)
            self.logger.print_it(f"Refinement executed in {time.time() - s} seconds.")
        elif self.mode == 'offline':
            pass
        else:
            raise ValueError(f"Mode should be either online or offline! Found '{self.mode}' instead!")
        # Copying correct indices to final map
        self.shadow_datasets_map = {i: copy.deepcopy(shadow_datasets_indices[i]) for i in range(self.n_shadow_datasets)}
        # Checking for correctness
        assert self.check_in_out_correctness(), f"Something went wrong with shadow dataset sampling!"
        self.logger.print_it(f"Shadow datasets are OK for {self.mode} mode!")

    def sample_indices_for_offline_shadow_datasets(self):
        """Draw each shadow dataset from the attacker's samples, auditing and calibration ones excluded, without
        replacement within a dataset.
        """
        available_indices = self.attacker_data_distribution.get('all').get_indices(mode='original')
        available_indices = [i for i in available_indices if i not in self.inserted_set]
        shadow_datasets_indices = {i: {} for i in range(self.n_shadow_datasets)}
        s = time.time()
        self.logger.print_it(f"Sampling all {self.n_shadow_datasets} shadow datasets...")
        for i in range(self.n_shadow_datasets):
            self.logger.print_it_same_line(f'Sampling shadow dataset {i+1}/{self.n_shadow_datasets}...', console_only=True)
            all_indexes = self._rng.choice(available_indices,
                                            self.n_samples_per_dataset,
                                            replace=False).tolist()
            shadow_datasets_indices[i] = all_indexes
        self.logger.set_logger_newline(console_only=True)
        self.logger.print_it(f"Sampling executed in {time.time() - s} seconds.")
        return shadow_datasets_indices

    def check_in_out_correctness(self):
        """Return whether each auditing and calibration sample is in as many shadow datasets as the mode says:
        half of them, rounded down, online, and none offline.
        """
        if self.mode == 'online':
            expected_num_ins = math.floor(self.n_shadow_datasets / 2)
            expected_num_outs = self.n_shadow_datasets - expected_num_ins
        elif self.mode == 'offline':
            expected_num_ins = 0
            expected_num_outs = self.n_shadow_datasets
        else:
            raise ValueError(f"Mode should be either online or offline! Found '{self.mode}' instead!")
        found_outcomes = []
        s = time.time()
        self.logger.print_it(f"Checking correctness of shadow datasets in {self.mode} mode for all {len(self.inserted_indices)} samples. This may take a while...")
        for k, index in enumerate(self.inserted_indices):
            self.logger.print_it_same_line(f'Checking correctness for sample {k+1}/{len(self.inserted_indices)}...', console_only=True)
            n_ins_found = 0
            n_outs_found = 0
            for shadow_index in range(self.n_shadow_datasets):
                if index in self.shadow_datasets_map[shadow_index]:
                    n_ins_found += 1
                else:
                    n_outs_found += 1
            outcome = [n_ins_found == expected_num_ins,
                        n_outs_found == expected_num_outs]
            found_outcomes += outcome
        final_outcome_str = 'positive' if all(found_outcomes) else 'negative'
        self.logger.set_logger_newline(console_only=True)
        self.logger.print_it(f"Checking executed in {time.time() - s} seconds with {final_outcome_str} outcome.")
        return all(found_outcomes)

    def sample_random_indices(self, num_data: int = 1000, exclude: set = None):
        """Draw num_data of the attacker's samples, neither auditing nor calibration ones, nor any in `exclude`."""
        exclude = exclude or set()
        available_indices = self.attacker_data_distribution.get('all').get_indices(mode='original')
        available_indices = [i for i in available_indices if i not in self.inserted_set and i not in exclude]
        if num_data > len(available_indices):
            raise ValueError(f"The population needs {num_data} of the attacker's samples outside the auditing and "
                             f"calibration ones, but only {len(available_indices)} are left: lower the population "
                             f"size (--attacker_robust_rand_pop_size for RMIA), or give the attacker more data with "
                             f"--attacker_data_split_perc.")
        self.logger.print_it(f"Sampling random sample dataset...")
        sampled_indices = self._population_rng.choice(available_indices,
                                        num_data,
                                        replace=False).tolist()
        return sampled_indices

    def get_random_population(self, indices: dict = None, num_data: int = None, labels: str = 'original'):
        """Return population samples of the attacker's data with their class labels: those at `indices`, or
        num_data new ones, at most 1,000.
        """
        if labels != 'original':
            raise ValueError(f"Population samples come with their class labels, labels mode 'original', not {labels}.")
        if indices is None:
            assert 0 < num_data <= 1000, f"Number of data to sample random population should be between 1 and 1000, received {num_data} instead!"
            indices = self.sample_random_indices(num_data=num_data)
        return SubsampledDataset(self.attacker_data_distribution.get('all'),
                                original_indices=indices,
                                strict=True)
    
    def get_map(self, index: int):
        """Return the original indices of shadow dataset `index`."""
        assert self.check_id(index), f"Invalid ID for shadow dataset you are trying to get map with id {index}"
        return self.shadow_datasets_map[index]
    
    def set_map(self, index: int, new_map: dict, force_new_index: bool = False):
        """Set the original indices of shadow dataset `index`, which may be a new id if force_new_index."""
        if not force_new_index:
            assert self.check_id(index), f"Invalid ID for shadow dataset you are trying to set map with id {index}"
        self.shadow_datasets_map[index] = new_map
    
    def get(self, index: int, labels: str = 'original'):
        """Return shadow dataset `index`, with the samples' class labels (labels mode 'original')."""
        assert self.check_id(index), f"Invalid ID for shadow dataset you are trying to get with id {index}"
        assert labels == 'original', (f"Invalid labels mode {labels} for shadow dataset {index}: shadow datasets "
                                      f"come with their class labels, labels mode 'original'!")
        # The attacker's samples of the shadow dataset, then its auditing samples (online), with their class labels,
        # which the shadow models train on.
        data_one = SubsampledDataset(self.attacker_data_distribution.get('all'),
                                    original_indices=self.shadow_datasets_map[index],
                                    strict=False)
        data_two = SubsampledDataset(self.auditing_dataset.get(labels=labels),
                                    original_indices=self.shadow_datasets_map[index],
                                    strict=False)
        datas = [data_one, data_two]
        data_full = MergedDataset(*datas)
        assert len(data_full) == len(self.shadow_datasets_map[index]), f"Length of returned shadow dataset with shadow labels should be equal to the number of samples in the shadow dataset map for index {index}! Found length {len(data_full)} and {len(self.shadow_datasets_map[index])} instead!"
        return data_full

    def get_by_indices(self, indices: list[int], labels: str = 'original'):
        """Return the shadow datasets with these ids, in a MultiDatasets."""
        datasets = MultiDatasets()
        for index in indices:
            datasets.add(self.get(index, labels=labels), index)
        return datasets

    def get_all(self, labels: str = 'original'):
        """Return every shadow dataset, in a MultiDatasets by id."""
        datasets = MultiDatasets()
        for index in range(self.n_shadow_datasets):
            datasets.add(self.get(index, labels=labels), index)
        return datasets
    
    def find_shadow_datasets_containing_sample_id(self, id: int):
        """Return the ids of the shadow datasets that contain the sample with this original index."""
        indices_found = []
        for index in range(self.n_shadow_datasets):
            if id in self.shadow_datasets_map[index]:
                indices_found.append(index)
        return indices_found
    
    def get_shadow_datasets_containing_sample_id(self, id: int, labels: str = 'original'):
        """Return the shadow datasets that contain the sample with this original index."""
        return self.get_by_indices(self.find_shadow_datasets_containing_sample_id(id=id),
                                    labels=labels)

    def get_num_dataset(self):
        """Return the number of shadow datasets."""
        return len(self.shadow_datasets_map.keys())
    
    def check_id(self, index: int):
        """Return whether a shadow dataset has this id."""
        return index in self.shadow_datasets_map.keys()
    
    def get_all_ids(self):
        """Return the shadow datasets' ids."""
        return list(self.shadow_datasets_map.keys())
    
    def get_all_samples_ids(self):
        """Return the original indices of every sample in any shadow dataset."""
        all_ids = []
        for index in range(self.n_shadow_datasets):
            all_ids += self.shadow_datasets_map[index]
        return list(set(all_ids))

    def get_all_samples_in_all_shadow_datasets(self, labels: str = 'original'):
        """Return every sample in any shadow dataset, once each, with its class label (labels mode 'original')."""
        assert labels == 'original', (f"Invalid labels mode {labels} for the samples of the shadow datasets: they "
                                      f"come with their class labels, labels mode 'original'!")
        all_indices = list(set().union(*[self.shadow_datasets_map[index] for index in range(self.n_shadow_datasets)]))
        # The attacker's samples, then the auditing samples (online), with their class labels.
        shadow_dist_indices = set(self.attacker_data_distribution.get('all').get_indices(mode='original'))
        auditing_samples_indices = set(self.auditing_dataset.get_all_ids())
        shadow_ids = [i for i in all_indices if i in shadow_dist_indices]
        auditing_ids = [i for i in all_indices if i in auditing_samples_indices]
        data_one = SubsampledDataset(self.attacker_data_distribution.get('all'),
                                    original_indices=shadow_ids,
                                    strict=True)
        data_two = SubsampledDataset(self.auditing_dataset.get(labels=labels),
                                    original_indices=auditing_ids,
                                    strict=True)
        datas = [data_one, data_two]
        data_full = MergedDataset(*datas)
        return data_full

    def indices_outside_shadow_dataset(self, index: int) -> list[int]:
        """Original indices of the attacker's samples outside shadow dataset `index`, auditing and calibration ones
        excluded: non-members of that shadow model."""
        assert self.check_id(index), f"Invalid ID for shadow dataset you are trying to get with id {index}"
        inside_set = set(self.shadow_datasets_map[index])
        all_available_data = self.attacker_data_distribution.get('all').get_indices(mode='original')
        return [i for i in all_available_data if i not in self.inserted_set and i not in inside_set]

    def sample_outside_shadow_dataset(self, index: int, num_data: int, labels: str = 'original'):
        """Draw num_data of the samples outside shadow dataset `index` (see indices_outside_shadow_dataset), with
        their class labels ('original'), or labelled 0 ('shadow').
        """
        assert labels in ['original', 'shadow'], \
            f"Invalid labels mode {labels} found when trying to sample outside shadow dataset with id {index}!"
        available_indices = self.indices_outside_shadow_dataset(index)
        assert len(available_indices) >= num_data, f"Not enough available data to sample outside shadow dataset! Requested {num_data} samples but only {len(available_indices)} are available."
        sampled_indices = self._outside_rng.choice(available_indices, num_data, replace=False).tolist()
        if labels == 'original':
            # If using original as labeling mode, we return the original labels but only for the samples in the shadow dataset.
            # This labeling mode is meant to be used when training shadow models over the shadow datasets, therefore we want to train them with the original labels of the samples they contain.
            return SubsampledDataset(self.attacker_data_distribution.get('all'),
                                    original_indices=sampled_indices,
                                    strict=True)
        elif labels == 'shadow':
            # If using shadow as a labeling mode, we return the shadow dataset with all samples labeled as non members (0) since we are sampling outside the shadow dataset selected with the index (regardless of their original membership). 
            # This labeling mode is meant to be used when working over trained shadow models that have seen the shadow dataset during training. 
            # Therefore, we want to learn to classify all their training data as non members.
            return ConstantLabelDataset(SubsampledDataset(self.attacker_data_distribution.get('all'),
                                                        original_indices=sampled_indices,
                                                        strict=True),
                                        constant_label=0)
        else:
            raise ValueError('Labels mode should be either mia, original or shadow!')

    def replicate_dataset(self, index: int, n_replicas: int):
        """Make shadow datasets 0 to n_replicas - 1 copies of shadow dataset `index`, for the attacks that train
        several models on one dataset; they call it on a single shadow dataset, index 0.
        """
        # Copy the chosen shadow dataset to ids 0 to n_replicas - 1.
        for i in range(n_replicas):
            self.set_map(index=i,
                        new_map=copy.deepcopy(self.shadow_datasets_map[index]),
                        force_new_index=True)
        # The methods that go through every shadow dataset count them from n_shadow_datasets.
        self.n_shadow_datasets = len(self.shadow_datasets_map)
