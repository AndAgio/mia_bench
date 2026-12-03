"""WSAM (Yue et al., KDD 2023): SAM with the sharpness as a weighted regularization term."""
import torch
import torch.distributed as dist
from typing import Callable

from .utils import BaseOptimizerStateMixin, asam_scale, disable_running_stats, enable_running_stats


class WSAM(BaseOptimizerStateMixin, torch.optim.Optimizer):
    """Weighted SAM (Yue et al., KDD 2023, https://arxiv.org/abs/2305.15817).

    The update adds to the gradient a sharpness term, the gradient at the perturbed weights minus the one at
    the original weights, weighted gamma / (1 - gamma). With decouple, the base optimizer (SGD) steps with
    the gradient, and the sharpness term, times the learning rate, is applied apart.
    """
    def __init__(
        self,
        params,
        base_optimizer,
        rho=0.05,
        gamma=0.9,
        sam_eps=1e-12,
        adaptive=False,
        eta=0.01,
        decouple=True,
        max_norm=None,
        **kwargs,
    ):
        """Wrap params, with rho the radius of the perturbation, gamma the weight of the sharpness term, sam_eps a
        stabilizer of the gradient norm, adaptive and eta the normalization of ASAM, decouple whether the
        sharpness term is applied apart from the base optimizer's step, and max_norm an optional clipping of the
        gradients; the other keyword arguments go to base_optimizer.
        """
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        assert 0.0 <= gamma < 1.0, f"Invalid gamma, should be in [0, 1): {gamma}"
        assert eta >= 0.0, f"Invalid eta, should be non-negative: {eta}"
        # print('Adaptive set to {}'.format(adaptive))

        # self.model = model
        self.decouple = decouple
        self.max_norm = max_norm
        alpha = gamma / (1 - gamma)
        defaults = dict(rho=rho, alpha=alpha, sam_eps=sam_eps, adaptive=adaptive, eta=eta, **kwargs)
        super(WSAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        """Move the weights by rho along the gradient, keeping the gradient at the original weights."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + group["sam_eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = asam_scale(p, group) ** 2 * p.grad * scale.to(p)
                p.add_(e_w, alpha=1.0)  # climb to the local maximum "w + e(w)"
                self.state[p]["e_w"] = e_w
                if torch.distributed.is_initialized():
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        if self.max_norm is not None:
            torch.nn.utils.clip_grad_norm_([p for group in self.param_groups for p in group["params"]], self.max_norm)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["grad"] = p.grad.detach().clone()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        """Restore the original weights, and update them with the gradient and the sharpness term."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if torch.distributed.is_initialized():
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                p.add_(self.state[p]["e_w"], alpha=-1.0)  # get back to "w" from "w + e(w)"

        if self.max_norm is not None:
            torch.nn.utils.clip_grad_norm_([p for group in self.param_groups for p in group["params"]], self.max_norm)

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not self.decouple:
                    p.grad.mul_(group["alpha"]).add_(self.state[p]["grad"], alpha=1.0 - group["alpha"])
                else:
                    self.state[p]["sharpness"] = p.grad.detach().clone() - self.state[p]["grad"]
                    p.grad.mul_(0.0).add_(self.state[p]["grad"], alpha=1.0)

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if self.decouple:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    p.add_(self.state[p]["sharpness"], alpha=-group["lr"] * group["alpha"])

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure: Callable, *args):
        """Take one WSAM step on the batch given by args.

        The closure, called as ``closure(*args, mean, backward, run_stats)``, computes the loss of args (inputs,
        targets, ...), averaged over the batch if mean, backpropagates it if backward, updates the BatchNorm running
        statistics only if run_stats, and returns the loss and the outputs.
        """
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass
        loss, outputs = closure(*args, mean=True, backward=True, run_stats=True)
        self.to_return = loss, outputs
        self.first_step(zero_grad=True)
        closure(*args, mean=True, backward=True, run_stats=False)
        self.second_step()

    def _grad_norm(self):
        """Return the gradients' norm over every parameter, each normalized as ASAM's in adaptive groups."""
        shared_device = self.param_groups[0]["params"][
            0
        ].device  # put everything on the same device, in case of model parallelism
        norm = torch.norm(
            torch.stack(
                [
                    (asam_scale(p, group) * p.grad).norm(p=2).to(shared_device)
                    for group in self.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
            ),
            p=2,
        )
        return norm
    
    def get_first_closure_outputs(self):
        """Return the loss and the outputs of the last step's first, clean pass, which the training loop records."""
        return self.to_return
