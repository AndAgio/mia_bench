from typing import Union
import numpy as np
import torch
import time
from src.mia.helpers.reference_thresholds import alpha_star, loss_like
from src.mia.attacks.base_mia import BaseMIA, MembershipScores
from src.mia.helpers.shadow_manager import ShadowManager
from src.utils import convert_to_hms
from src.utils.configs import AttackerConfigs, TrainConfigs

BATCH_SIZE = 256


class AttackRMIA(BaseMIA):
    """Attack-R: compares the target's score on a sample with the scores of reference models.

    Paper: "Enhanced Membership Inference Attacks against Machine Learning Models",
    https://arxiv.org/abs/2111.09679. Documentation: docs/attacks/attack_r_p.md.
    Each sample is scored by -alpha_star, the smallest false-positive rate at which its reference models' threshold
    makes it a member, as the authors' figure code computes it. It is a member when alpha_star is at most
    --attacker_rmia_alpha.
    """
    def __init__(self, 
                defender_model: torch.nn.Module,
                attacker_configs: AttackerConfigs):
        """Check the settings, then sample the shadow datasets and build the reference models."""
        super().__init__(defender_model=defender_model, attacker_configs=attacker_configs)
        assert self.shadow_configs.n_shadow_datasets >= 1, f"When using Attack-R MIA, at least 1 shadow dataset must be used!"
        assert self.shadow_configs.mode == 'offline', f"When using Attack-R MIA, only offline shadow datasets are supported!"
        assert self.attack_configs.r_score_type in ['loss', 'confidence', 'entropy'], f"When using Attack-R MIA, r_score_type must be one of ['loss', 'confidence', 'entropy']!"
        if not 0 <= self.attack_configs.r_alpha <= 1:
            raise ValueError(f"--attacker_rmia_alpha must lie between 0 and 1, got {self.attack_configs.r_alpha}.")
        self.logger.print_it(f"Working with Attack-R and scoring mode {self.attack_configs.r_score_type}!")
        self.name = f"Attack-R {self.attack_configs.r_score_type} attacker"
        self.shadow_manager = ShadowManager(logger=self.logger)
        self.logger.print_it(f"{self.name}: sampling of shadow datasets...")
        self.shadow_manager.sample_shadow_datasets(attacker_data_distribution=self.attacker_data_distribution,
                                                    auditing_dataset=self.audit_manager,
                                                    calibration_dataset=self.calibration_manager,
                                                    shadow_configs=self.shadow_configs,
                                                    cache_folder=self.attacker_folder)
        self.logger.print_it(f"{self.name}: definition of shadow models...")
        self.shadow_manager.build_shadow_models(seed=self.seed, n_models=self.shadow_configs.n_shadow_datasets,
                                                model_configs=self.model_configs)

    def optimize(self, train_config: TrainConfigs):
        """Train every reference model on its shadow dataset."""
        self.logger.print_it(f"{self.name}: training all shadow models. This will take a while. Sit back and chill...")
        start = time.time()
        self.shadow_manager.train_all(train_configs=train_config,
                                        labels_mode='original')
        stop = time.time()
        self.reset_logger()
        h, m, s = convert_to_hms(stop-start)
        self.logger.print_it(f"{self.name}: done optimizing. It took {h}:{m:02d}:{s:02d}...")

    def score(self, dataset, device: Union[torch.device, str] = 'cpu'):
        """Score each sample by -alpha_star against its reference models' scores; members score higher."""
        start = time.time()
        if isinstance(device, str):
            device = AttackRMIA.get_device(dev_str=device)
        audit_dataset = dataset
        audit_loader = torch.utils.data.DataLoader(audit_dataset, batch_size=BATCH_SIZE, shuffle=False)
        self.logger.print_it(f"{self.name}: computing scores. This may take a while...")
        # Build reference loss matrix
        self.logger.print_it(f"{self.name}: building reference loss matrix. This may take a while...")
        start_ref = time.time()
        shadow_models = self.shadow_manager.get_all_models()
        ref_matrix = np.zeros((len(shadow_models), len(audit_dataset)))
        for i, shadow_model in shadow_models.items():
            losses = []
            for batch_index, (data, label, _, _) in enumerate(audit_loader):
                self.logger.print_it_same_line(f"{self.name}: computing reference losses for shadow model {i+1}/{len(shadow_models)} and batch {batch_index+1}/{len(audit_loader)}...", console_only=True)
                data = data.to(device)
                label = label.to(device)
                losses.append(
                    self.compute_batch_scores(model=shadow_model, 
                                            data=data, 
                                            label=label)
                )
            ref_matrix[i] = np.concatenate(losses, axis=0)
        self.logger.set_logger_newline(console_only=True)
        self.logger.print_it(f"{self.name}: built reference loss matrix in {time.time() - start_ref:.2f}s.")
        # compute target model batch losses
        self.logger.print_it(f"{self.name}: forwarding through auditing and thresholding. This may take a while...")
        start_thresh = time.time()
        target_losses = []
        for batch_index, (data, label, _, _) in enumerate(audit_loader):
            self.logger.print_it_same_line(f"{self.name}: forwarding through auditing and thresholding for batch {batch_index+1}/{len(audit_loader)}...", console_only=True)
            data = data.to(device)
            label = label.to(device)
            target_losses.append(
                self.compute_batch_scores(model=self.defender_model, 
                                        data=data, 
                                        label=label)
            )
        self.logger.set_logger_newline(console_only=True)
        target_losses = np.concatenate(target_losses, axis=0)
        score_type = self.attack_configs.r_score_type
        alpha_stars = alpha_star(loss_like(ref_matrix, score_type), loss_like(target_losses, score_type))
        scores = -alpha_stars
        decisions = alpha_stars <= self.attack_configs.r_alpha
        self.logger.print_it(f"{self.name}: auditing forward and thresholding completed in {time.time() - start_thresh:.2f}s.")
        stop = time.time()
        h, m, s = convert_to_hms(stop-start)
        self.logger.print_it(f"{self.name}: score computation done! Time taken: {h}:{m:02d}:{s:02d}...")
        return [MembershipScores(scores, decisions=decisions)]

    def compute_batch_scores(self, model: torch.nn.Module, data: torch.Tensor, label: torch.Tensor):
        """Return the model's score of each sample in the batch: its loss, highest confidence or prediction entropy."""
        model.eval()
        with torch.no_grad():
            out = model(data)
            if self.attack_configs.r_score_type == "confidence":
                scores = self.softmax_confidence(out).cpu().numpy()
            elif self.attack_configs.r_score_type == "entropy":
                scores = self.prediction_entropy(out).cpu().numpy()
            elif self.attack_configs.r_score_type == "loss":
                criterion = torch.nn.CrossEntropyLoss(reduction="none")
                scores = criterion(out, label).cpu().numpy()
            else:
                raise ValueError(f"Unsupported scoring type '{self.attack_configs.r_score_type}'.")
        return scores

    @staticmethod
    def softmax_confidence(logits):
        """
        Returns the maximum softmax confidence.
        """
        probs = torch.softmax(logits, dim=-1)
        return torch.max(probs, dim=-1).values

    @staticmethod
    def prediction_entropy(logits):
        """
        Returns entropy of the softmax distribution:
        - sum(p * log(p)) across classes.
        """
        probs = torch.softmax(logits, dim=-1)
        log_probs = torch.log(probs + 1e-12)
        entropy = -torch.sum(probs * log_probs, dim=-1)
        return entropy

