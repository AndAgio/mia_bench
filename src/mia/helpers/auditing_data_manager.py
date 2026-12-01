"""The auditing set: the members and non-members of the target model whose membership is inferred."""
import math
import numpy as np
from src.data.helpers import MultiDatasets, ConstantLabelDataset, SubsampledDataset, MergedDataset
from src.utils.configs import AuditingDataConfigs
from src.utils.log import Loggable, MyLogger


class AuditingDatasetManager(Loggable):
    """Samples the auditing set: members from the defender's training set, non-members from its test set.

    The samples keep their original indices, by which the attacks and the results identify them.
    """
    def __init__(self, defender_datasets: MultiDatasets, configs: AuditingDataConfigs, logger: MyLogger = None): 
        """Draw configs.n_auditing_samples samples with configs.seed, a share configs.in_perc of them members."""
        super().__init__(logger=logger)
        assert defender_datasets is not None
        assert defender_datasets.n_splits() >= 2
        self.defender_datasets = defender_datasets
        assert 'train' in defender_datasets.get_ids() and 'test' in defender_datasets.get_ids()
        assert configs.n_auditing_samples > 0
        assert 0 < configs.in_perc < 1
        n_samples_to_pick_from_train = math.floor(configs.n_auditing_samples * configs.in_perc)
        n_samples_to_pick_from_test = configs.n_auditing_samples - n_samples_to_pick_from_train
        assert n_samples_to_pick_from_train < len(self.defender_datasets.get('train')), f"Trying to pick {n_samples_to_pick_from_train} samples from train but it only contains {len(self.defender_datasets.get('train'))} samples!"
        assert n_samples_to_pick_from_test < len(self.defender_datasets.get('test')), f"Trying to pick {n_samples_to_pick_from_test} samples from test but it only contains {len(self.defender_datasets.get('test'))} samples!"
        
        # TODO: add option to sample from the attacker dataset instead of the defender test dataset for the non-members, to be used when the number of non-members requested is large.
        # Issue URL: https://github.com/AndAgio/mia_bench/issues/42
        # assignees: AndAgio.

        self.n_auditing_samples = configs.n_auditing_samples
        self.seed = configs.seed
        self._rng = np.random.default_rng(seed=self.seed)
        self.in_auditing_dataset = None
        self.in_ids = None
        self.out_auditing_dataset = None
        self.out_ids = None
        self.full_auditing_dataset = None
        self.all_ids = None
        self._sample(n_samples_to_pick_from_train, n_samples_to_pick_from_test)

    def _sample(self, n_samples_to_pick_from_train: int, n_samples_to_pick_from_test: int):
        """Draw the members and the non-members, each without replacement."""
        self.logger.print_it(f"Sampling auditing dataset with {n_samples_to_pick_from_train} samples picked from train and {n_samples_to_pick_from_test} samples picked from test...")
        defender_train_original_sample_indexes = self.defender_datasets.get('train').get_indices(mode='original') 
        defender_test_original_sample_indexes = self.defender_datasets.get('test').get_indices(mode='original')
        member_original_sample_indexes = self._rng.choice(defender_train_original_sample_indexes,
                                                        n_samples_to_pick_from_train,
                                                        replace=False).tolist()
        non_member_original_sample_indexes = self._rng.choice(defender_test_original_sample_indexes,
                                                            n_samples_to_pick_from_test,
                                                            replace=False).tolist()
        self.in_ids = member_original_sample_indexes
        self.in_auditing_dataset = SubsampledDataset(self.defender_datasets.get('train'),
                                                        member_original_sample_indexes,
                                                        strict=True)
        self.out_ids = non_member_original_sample_indexes
        self.out_auditing_dataset = SubsampledDataset(self.defender_datasets.get('test'),
                                                        non_member_original_sample_indexes,
                                                        strict=True)
        self.all_ids = member_original_sample_indexes + non_member_original_sample_indexes
        datas = [self.in_auditing_dataset, self.out_auditing_dataset]
        self.full_auditing_dataset = MergedDataset(*datas)
        assert self.full_auditing_dataset.get_indices(mode='original') == self.all_ids, f"Full auditing dataset original indices should match the combined in and out ids! Found {self.full_auditing_dataset.get_indices(mode='original')} and {self.all_ids} instead!"
    
    def get_members_only(self):
        """Return the members, with their class labels."""
        assert self.in_auditing_dataset is not None
        return self.in_auditing_dataset
    
    def get_non_members_only(self):
        """Return the non-members, with their class labels."""
        assert self.out_auditing_dataset is not None
        return self.out_auditing_dataset
    
    def get_members_ids(self):
        """Return the members' original indices."""
        assert self.in_ids is not None
        return self.in_ids
    
    def get_non_members_ids(self):
        """Return the non-members' original indices."""
        assert self.out_ids is not None
        return self.out_ids
    
    def get_all_ids(self):
        """Return the original indices of the members, then of the non-members, the order get() yields them in."""
        assert self.all_ids is not None
        return self.all_ids

    def get_membership_labels(self):
        """Return 1 for the members and 0 for the non-members, in the order get() yields them."""
        return np.asarray([1] * len(self.in_ids) + [0] * len(self.out_ids), dtype=np.int64)
    
    def get(self, labels: str = 'mia'):
        """Return the auditing set, members first: labelled 1 for members and 0 for non-members ('mia'), or with
        their class labels ('original'), as the attacks score it.
        """
        self.logger.print_it(f"Getting auditing dataset with {labels} labels...")
        if labels == 'mia':
            datasets_to_merge = [ConstantLabelDataset(self.in_auditing_dataset,
                                                    constant_label=1),
                                ConstantLabelDataset(self.out_auditing_dataset,
                                                    constant_label=0),]
            return MergedDataset(*datasets_to_merge)
        elif labels == 'original':
            datasets_to_merge = [self.in_auditing_dataset, self.out_auditing_dataset]
            return MergedDataset(*datasets_to_merge)
        else:
            raise ValueError('Labels mode should be either mia or original!')

