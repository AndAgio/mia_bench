"""The shadow models of an attack and the shadow datasets they train on, paired by id."""
import dataclasses
import os
from typing import List, Optional, Union

import torch
from src.trainer.train_manager import TrainManager
from src.mia.helpers.shadow_data_manager import ShadowDatasetsManager
from src.mia.helpers.shadow_models_manager import ShadowModelsManager
from src.data.helpers import MultiDatasets
from src.mia.helpers.auditing_data_manager import AuditingDatasetManager
from src.mia.helpers.calibration_data_manager import CalibrationDatasetManager
from src.utils.configs import ShadowDataConfigs, TrainConfigs, ModelConfigs
from src.utils.log import Loggable, MyLogger, get_logger, logging_crashes
from src.utils.seeding import seed_for


def release_accelerator_memory():
    """Return the memory the accelerator caches from a finished training to the system.

    The caching allocators keep freed blocks for reuse, and a model of another architecture or size reuses few of
    them: on MPS, training several large shadow models in a row otherwise fills the memory and swaps.
    """
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seeded_train_configs(train_config: TrainConfigs, index: int) -> TrainConfigs:
    """Return the training options of shadow model `index`: the given ones, with the seed plus the index.

    Shadow models that train on the same data then see different batches and augmentation, not only different initial
    weights. Without a seed, the options are returned unchanged.
    """
    if train_config.seed is None:
        return train_config
    return dataclasses.replace(train_config, seed=train_config.seed + index)


class ShadowManager(Loggable):
    """Pairs each shadow dataset with the shadow model that trains on it, under the same id.

    The attacks that train shadow models reach them and their data through it: they train the models, then
    read a shadow dataset's samples, the samples outside it, or population samples from the attacker's data.
    """
    def __init__(self, shadow_data: ShadowDatasetsManager = None, shadow_models: ShadowModelsManager = None, logger: MyLogger = None):
        """Hold the shadow datasets and models, if given, which must be as many."""
        super().__init__(logger=logger)
        if shadow_data is not None and shadow_models is not None:
            assert shadow_data.get_num_dataset() == shadow_models.get_num_models(), f"The number of shadow datasets and models should be the same!"
        self.shadow_data = shadow_data
        self.shadow_models = shadow_models

    def sample_shadow_datasets(self, attacker_data_distribution: MultiDatasets,
                               auditing_dataset: AuditingDatasetManager, shadow_configs: ShadowDataConfigs,
                               cache_folder: Optional[Union[str, os.PathLike]] = None,
                               calibration_dataset: CalibrationDatasetManager = None):
        """Sample the shadow datasets from the attacker's data, or load those stored in cache_folder (see
        ShadowDatasetsManager).
        """
        if self.shadow_models is not None:
            assert shadow_configs.n_shadow_datasets == self.shadow_models.get_num_models(), f"Number of shadow datasets you're trying to sample does not match the number of shadow models already built!"
        self.shadow_data = ShadowDatasetsManager(attacker_data_distribution=attacker_data_distribution,
                                                auditing_dataset=auditing_dataset,
                                                shadow_configs=shadow_configs,
                                                cache_folder=cache_folder,
                                                calibration_dataset=calibration_dataset,
                                                logger=self.logger)

    def build_shadow_models(self, seed: int, n_models: int, model_configs: ModelConfigs,
                            architectures: List[str] = None):
        """Build one shadow model per shadow dataset: of the given architectures, or all of the attacker's. The
        attack's seed sets their initial weights."""
        if self.shadow_data is not None:
            assert n_models == self.shadow_data.get_num_dataset(), f"Number of shadow models you're trying to build does not match the number of shadow datasets already sampled!"
        # Seeded here: each trainer seeds only when its training starts, after the models are built.
        seed_for(seed, 'shadow models')
        self.shadow_models = ShadowModelsManager(n_models=n_models,
                                                model_configs=model_configs,
                                                architectures=architectures,
                                                logger=self.logger)

    def train_single_model(self, id: int, train_configs: TrainConfigs, labels_mode: str = 'original'):
        """Train shadow model `id` on shadow dataset `id`, with its class labels (labels mode 'original'), and keep
        its last epoch.
        """
        assert self.shadow_models.check_id(id), f"Invalid ID for shadow model to be trained with id {id}"
        assert self.shadow_data.check_id(id), f"Invalid ID for shadow dataset to be used to train the shadow model with id {id}"
        assert labels_mode == 'original', (f"Invalid labels mode {labels_mode} for shadow model {id}: shadow models "
                                           f"train on the class labels, labels mode 'original'!")
        logger = get_logger(name='{} shadow {}'.format(self.logger.name, id),
                            log_folder=self.logger.get_folder(),
                            mode=self.logger.get_mode(),
                            catch_crashes=False)
        with logging_crashes(logger, self.logger):
            train_manager = TrainManager(train_configs=train_configs,
                                        name='shadow_{}'.format(id),
                                        logger=logger)
            dataset = self.shadow_data.get(index=id, labels=labels_mode)
            wrapped_dataset = MultiDatasets([dataset], ids=['train'])
            train_manager.initialize_train(dataset=wrapped_dataset,
                                            model=self.shadow_models.get(index=id),
                                            configs=train_configs)
            model = train_manager.train(return_best_model=False,
                                        return_last_model=True,
                                        return_stats=False)
        self.shadow_models.update(index=id,
                                model=model)
        del train_manager
        release_accelerator_memory()
        self.logger.print_it(f"Finished training shadow model with ID {id} on the corresponding dataset!")

    def train_all(self, train_configs: TrainConfigs, labels_mode: str = 'original'):
        """Train every shadow model on its shadow dataset, one after the other."""
        assert self.shadow_data.get_all_ids() == self.shadow_models.get_all_ids(), f"Shadow models and dataset indices do not correspond one to one!"
        for id in self.shadow_data.get_all_ids():
            self.train_single_model(id=id,
                                    train_configs=train_configs,
                                    labels_mode=labels_mode)
        self.logger.print_it('Finished training all shadow models on all shadow datasets!')

    def get_all_models(self):
        """Return the shadow models, as a dict by id."""
        return self.shadow_models.get_all()
    
    def get_all_datasets(self, labels: str = 'original'):
        """Return every shadow dataset, in a MultiDatasets by id."""
        return self.shadow_data.get_all(labels=labels)
    
    def get_model(self, index: int):
        """Return shadow model `index`."""
        return self.shadow_models.get(index=index)
    
    def update_model(self, index: int, model: torch.nn.Module):
        """Replace shadow model `index`."""
        self.shadow_models.update(index=index, model=model)
    
    def get_dataset(self, index: int, labels: str = 'original'):
        """Return shadow dataset `index`."""
        return self.shadow_data.get(index=index,
                                    labels=labels)
    
    def get_all_model_indeces(self):
        """Return the shadow models' ids."""
        return self.shadow_models.get_all_ids()
    
    def get_all_dataset_indices(self):
        """Return the shadow datasets' ids."""
        return self.shadow_data.get_all_ids()
    
    def get_n_models(self):
        """Return the number of shadow models."""
        return self.shadow_models.get_num_models()
    
    def get_n_datasets(self):
        """Return the number of shadow datasets."""
        return self.shadow_data.get_num_dataset()
    

    def get_all_in_dataset_for_sample_id(self, id: int, labels: str = 'original'):
        """Return the shadow datasets that contain the sample with this original index."""
        return self.shadow_data.get_shadow_datasets_containing_sample_id(id=id,
                                                                        labels=labels)
    
    def find_all_in_dataset_indices_for_sample_id(self, id: int):
        """Return the ids of the shadow datasets that contain the sample with this original index: the shadow
        models that trained on it.
        """
        return self.shadow_data.find_shadow_datasets_containing_sample_id(id=id)
    
    def sample_random_population_indices(self, num_data: int = None, exclude: set = None):
        """Draw num_data population samples from the attacker's pool, none of them in `exclude`."""
        return self.shadow_data.sample_random_indices(num_data=num_data, exclude=exclude)
    
    def get_random_population(self, indices: dict = None, num_data: int = None, labels: str = 'original'):
        """Return population samples of the attacker's data with their class labels: those at `indices`, or
        num_data new ones.
        """
        return self.shadow_data.get_random_population(indices=indices,
                                                    num_data=num_data,
                                                    labels=labels)
    
    def get_all_samples_ids(self):
        """Return the original indices of every sample in any shadow dataset."""
        return self.shadow_data.get_all_samples_ids()
    
    def get_all_samples_in_all_shadow_datasets(self, labels: str = 'original'):
        """Return every sample in any shadow dataset, once each."""
        return self.shadow_data.get_all_samples_in_all_shadow_datasets(labels=labels)
    
    def sample_outside_shadow_dataset(self, index: int, num_data: int, labels: str = 'original'):
        """Draw num_data of the attacker's samples outside shadow dataset `index`, none of them auditing or
        calibration samples: non-members of shadow model `index`.
        """
        return self.shadow_data.sample_outside_shadow_dataset(index=index, num_data=num_data, labels=labels)
    
    def train_single_model_on_given_dataset(self, id: int, train_configs: TrainConfigs, dataset: MultiDatasets):
        """Train shadow model `id` on the given datasets rather than on its shadow dataset, and keep its last epoch."""
        assert self.shadow_models.check_id(id), f"Invalid ID for shadow model to be trained with id {id}"
        assert isinstance(dataset, MultiDatasets), f"Expected dataset to be of type MultiDatasets, got {type(dataset)} instead when trying to train shadow model with ID {id} on given dataset!"
        logger = get_logger(name='{} shadow {}'.format(self.logger.name, id),
                            log_folder=self.logger.get_folder(),
                            mode=self.logger.get_mode(),
                            catch_crashes=False)
        with logging_crashes(logger, self.logger):
            train_manager = TrainManager(train_configs=train_configs,
                                        name='shadow_{}'.format(id),
                                        logger=logger)
            train_manager.initialize_train(dataset=dataset,
                                            model=self.shadow_models.get(index=id),
                                            configs=train_configs)
            model = train_manager.train(return_best_model=False,
                                        return_last_model=True,
                                        return_stats=False)
        self.shadow_models.update(index=id,
                                model=model)
        del train_manager
        release_accelerator_memory()
        self.logger.print_it(f"Finished training shadow model with ID {id} on the corresponding dataset!")

    def add_dataset_replicas(self, index: int, n_replicas: int):
        """Make shadow datasets 0 to n_replicas - 1 copies of shadow dataset `index`, for the attacks that train
        several models on one dataset.
        """
        self.shadow_data.replicate_dataset(index=index, n_replicas=n_replicas)