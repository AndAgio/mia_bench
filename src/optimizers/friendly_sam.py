"""F-SAM (Li et al., CVPR 2024): SAM perturbing along the gradient minus its moving average."""
import torch
from .utils import BaseOptimizerStateMixin, asam_scale, get_global_gradient_norm
from typing import Callable


class FriendlySAM(BaseOptimizerStateMixin, torch.optim.Optimizer):
    """Friendly SAM (Li et al., CVPR 2024, https://arxiv.org/abs/2403.12350).

    The perturbation follows the gradient minus sigma times its moving average, of decay lmbda: the part of
    the gradient specific to the batch, rather than the whole of it. The base optimizer (SGD) makes the update.
    """
    def __init__(
        self,
        params,
        base_optimizer,
        rho: float = 0.05,
        sigma: float = 1.0,
        lmbda: float = 0.9,
        adaptive: bool = False,
        eta: float = 0.01,
        perturb_eps: float = 1e-12,
        **kwargs,
    ):
        """Wrap params, with rho the radius of the perturbation, sigma and lmbda the weight and the decay of the
        gradients' moving average, adaptive and eta the normalization of ASAM, and perturb_eps a stabilizer of
        the norm; the other keyword arguments go to base_optimizer.
        """
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        assert sigma >= 0.0, f"Invalid sigma, should be non-negative: {sigma}"
        assert 0.0 <= lmbda <= 1.0, f"Invalid lmbda, should be in [0, 1]: {lmbda}"
        assert eta >= 0.0, f"Invalid eta, should be non-negative: {eta}"
        assert perturb_eps >= 0.0, f"Invalid perturb_eps, should be non-negative: {perturb_eps}"
        # print('Adaptive set to {}'.format(adaptive))

        self.perturb_eps = perturb_eps

        defaults = {'rho': rho, 'sigma': sigma, 'lmbda': lmbda, 'adaptive': adaptive, 'eta': eta}
        defaults.update(kwargs)

        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    def __str__(self) -> str:
        """Return the optimizer's name."""
        return 'FriendlySAM'

    def init_group(self, group, **kwargs) -> None:
        """Do nothing: the moving average is created at the first step."""
        pass

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        """Update the moving average of the gradients, then move the weights by rho along the gradient minus sigma
        times the average (Algorithm 1 of the paper).
        """
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                # Algorithm 1 of the paper: m_t = lmbda * m_{t-1} + (1 - lmbda) * g_t from the raw gradient, with
                # m_{-1} = 0, then perturbation along d_t = g_t - sigma * m_t. The official code starts from m = g_0
                # and subtracts m_{t-1}, which gives the same direction with sigma = 1 once the start has faded.
                if 'momentum' not in state:
                    state['momentum'] = torch.zeros_like(grad)
                momentum = state['momentum']
                momentum.lerp_(grad, weight=1.0 - group['lmbda'])
                grad.sub_(momentum, alpha=group['sigma'])

        device = self.param_groups[0]['params'][0].device

        grad_norm = get_global_gradient_norm(self.param_groups, device).add_(self.perturb_eps)

        for group in self.param_groups:
            scale = group['rho'] / grad_norm

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad

                self.state[p]['old_p'] = p.clone()

                e_w = asam_scale(p, group) ** 2 * grad * scale.to(p)

                p.add_(e_w)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        """Restore the original weights, and step the base optimizer with the gradient at the perturbed ones."""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                p.data = self.state[p]['old_p']

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure: Callable, *args):
        """Take one F-SAM step on the batch given by args.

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

    def get_first_closure_outputs(self):
        """Return the loss and the outputs of the last step's first, clean pass, which the training loop records."""
        return self.to_return
