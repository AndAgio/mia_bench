"""ESAM (Du et al., ICLR 2022): SAM with stochastic weight perturbation and data selection."""
import torch
import random
import math
from .utils import BaseOptimizerStateMixin, asam_scale
from typing import Callable


class ESAM(BaseOptimizerStateMixin, torch.optim.Optimizer):
    """Efficient SAM (Du et al., ICLR 2022, https://arxiv.org/abs/2110.03141).

    Each step perturbs a random share beta of the parameter tensors, computing gradients only for those, and
    updates on the share gamma of the batch whose loss the perturbation increases the most. The base optimizer
    (SGD) makes the update.
    """
    def __init__(self, params, base_optimizer, rho=0.05,beta=1.0,gamma=1.0,adaptive=False,eta=0.01,**kwargs):
        """Wrap params, with rho the radius of the perturbation, beta and gamma the shares of tensors and samples,
        and adaptive and eta the normalization of ASAM; the other keyword arguments go to base_optimizer.
        """
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        assert eta >= 0.0, f"Invalid eta, should be non-negative: {eta}"
        assert 0.0 < beta <= 1.0, f"Invalid beta, should be in (0, 1]: {beta}"
        assert 0.0 < gamma <= 1.0, f"Invalid gamma, should be in (0, 1]: {gamma}"
        # print('Adaptive set to {}'.format(adaptive))
        self.beta = beta
        self.gamma = gamma

        defaults = dict(rho=rho, beta=beta, gamma=gamma, adaptive=adaptive, eta=eta, **kwargs)
        super(ESAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
        
        for group in self.param_groups:
            group["rho"] = rho
        self.paras = None

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """Move the weights by rho along the gradient, scaled by 1 / sqrt(beta) since only a share beta of the
        tensors has a gradient (Eq. 5 of the paper).
        """
        #first order sum 
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            # Stochastic weight perturbation, Eq. 5 of the paper: a = m * eps / beta, with eps SAM's perturbation over
            # all the weights and m the mask of the chosen tensors, so that the expected perturbation is SAM's. Only the
            # gradients of the chosen tensors are computed, and their norm is about sqrt(beta) times the full one, hence
            # the division by sqrt(beta). The official code divides by beta, which gives an expected perturbation
            # 1 / sqrt(beta) times SAM's.
            scale = group["rho"] / (grad_norm + 1e-7) / math.sqrt(self.beta)
            for p in group["params"]:
                if p.grad is None: continue
                #original sam 
                # e_w = p.grad * scale.to(p)
                # asam 
                e_w = asam_scale(p, group) ** 2 * p.grad * scale.to(p)
                p.add_(e_w * 1)  # climb to the local maximum "w + e(w)"
                self.state[p]["e_w"] = e_w



        if zero_grad: self.zero_grad()


    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """Restore the original weights, and step the base optimizer with the gradient at the perturbed ones."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or not self.state[p]: continue
                p.sub_(self.state[p]["e_w"])  # get back to "w" from "w + e(w)"
                self.state[p]["e_w"] = 0

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if zero_grad: self.zero_grad()

    def step(self, closure: Callable, *args):
        """Take one ESAM step on the batch given by args.

        The closure, called as ``closure(*args, mean, backward, run_stats)``, computes the loss of args (inputs,
        targets, ...), averaged over the batch if mean, backpropagates it if backward, updates the BatchNorm running
        statistics only if run_stats, and returns the loss and the outputs.
        Every tensor of args holds one entry per sample, so that the selected samples can be taken from all of them.
        """
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass

        # Stochastic weight perturbation: each parameter tensor (the paper's "basic parameter unit", Appendix A.4) is
        # perturbed with probability beta, at least one of them. The others are left out of the first backward pass,
        # which is where the computation is saved, with requires_grad=False as in the official code, but only during
        # that pass: the official code chooses them at the end of the previous step and leaves them frozen in between,
        # and turns requires_grad on for every parameter, including those frozen on purpose.
        trainable = [p for group in self.param_groups for p in group["params"] if p.requires_grad]
        skipped = [p for p in trainable if random.random() > self.beta]
        if skipped and len(skipped) == len(trainable):
            skipped.pop(random.randrange(len(skipped)))
        for p in skipped:
            p.requires_grad_(False)
        try:
            loss, outputs = closure(*args, mean=False, backward=False, run_stats=True)
            l_before = loss.clone().detach()
            self.to_return = loss.mean(), outputs
        finally:
            for p in skipped:
                p.requires_grad_(True)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            # DDP expects every trainable parameter's hook on each backward. Parameters skipped by the
            # stochastic forward contribute zero locally, so ranks can still reduce the full gradient together.
            for p in skipped:
                loss = loss + 0 * p.sum()
        loss.mean().backward()
        self.first_step(zero_grad=True)
        if l_before.dim() == 0:
            # A loss of the whole batch (e.g. MMD, a function of the set of outputs) has no per-sample values to
            # select samples by: all of them are used, as in SAM.
            selected = args
        else:
            with torch.no_grad():
                # At the perturbed weights: BatchNorm running statistics are only updated by the clean pass, as in SAM.
                l_after, _ = closure(*args, mean=False, backward=False, run_stats=False)
                instance_sharpness = l_after-l_before
                # Sharpness-sensitive data selection: the gamma * |B| samples whose loss increases the most (at least
                # one). The official code keeps the samples above the k-th largest value instead, which is one sample
                # fewer, or none at all for small batches or ties.
                position = max(1, math.ceil(len(instance_sharpness) * self.gamma))
                indices = torch.topk(instance_sharpness, position).indices
            selected = [arg[indices] if isinstance(arg, torch.Tensor) else arg for arg in args]
        closure(*selected, mean=True, backward=True, run_stats=False)
        self.second_step()

    def _grad_norm(self):
        """Return the gradients' norm over every parameter, each normalized as ASAM's in adaptive groups."""
        shared_device = self.param_groups[0]["params"][0].device  # put everything on the same device, in case of model parallelism
        norm = torch.norm(
                    torch.stack([
                        #original sam 
                        # p.grad.norm(p=2).to(shared_device)
                        #asam 
                        (asam_scale(p, group) * p.grad).norm(p=2).to(shared_device)
                        for group in self.param_groups for p in group["params"]
                        if p.grad is not None
                    ]),
                    p=2
                )
        return norm
    
    def get_first_closure_outputs(self):
        """Return the loss and the outputs of the last step's first, clean pass, which the training loop records."""
        return self.to_return
