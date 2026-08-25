"""
Muon optimizer with Newton-Schulz orthogonalization.

Muon (MomentUm Orthogonalized by Newton-schulz) replaces the raw momentum
update for 2D+ parameters with its nearest semi-orthogonal matrix, computed
via a quintic Newton-Schulz iteration rather than an exact (and much more
expensive) SVD.

Given a matrix G, Newton-Schulz orthogonalization iterates:

    X_{t+1} = a * X_t + b * X_t (X_t^T X_t) + c * X_t (X_t^T X_t)^2

starting from X_0 = G / ||G||_F, with coefficients (a, b, c) chosen so the
iteration converges quickly to the orthogonal polar factor of G while
staying stable for the full spectrum of singular values in [0, 1].
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Orthogonalize a matrix via a quintic Newton-Schulz iteration.

    Computes an approximation to U @ V^T where G = U @ S @ V^T is the SVD of
    G, i.e. the nearest semi-orthogonal matrix to G in Frobenius norm (the
    "zeroth power" of G, since singular values are driven to 1 rather than
    being preserved). Runs in bfloat16 for speed; the iteration is empirically
    insensitive to low precision.

    Args:
        G: input matrix (or batch of matrices, with the last two dims treated
            as the matrix dims). Works for both tall and wide matrices.
        steps: number of Newton-Schulz iterations (5 is the standard choice).
        eps: numerical floor added to the Frobenius norm during normalization.

    Returns:
        A tensor of the same shape as G, approximately semi-orthogonal.
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()

    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)

    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if transposed:
        X = X.mT

    return X.to(G.dtype)


class Muon(Optimizer):
    """Muon: SGD-momentum with Newton-Schulz orthogonalized updates.

    Intended for the 2D+ weight matrices of hidden layers (e.g. linear and
    conv kernels). Use a standard optimizer such as AdamW for embeddings,
    the final classification head, and any 1D parameters (biases, norms).

    Args:
        params: iterable of parameters to optimize. Every parameter must
            have ndim >= 2 (reshape conv filters to 2D before passing, or
            filter them out and optimize separately).
        lr: learning rate.
        momentum: momentum coefficient for the internal SGD buffer.
        nesterov: whether to use Nesterov-style momentum.
        ns_steps: number of Newton-Schulz iterations used to orthogonalize
            the momentum buffer each step.
        weight_decay: decoupled weight decay coefficient.
    """

    def __init__(
        self,
        params,
        lr: float = 2e-2,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        if lr < 0.0:
            raise ValueError(f"invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"invalid momentum: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"invalid ns_steps: {ns_steps}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim < 2:
                    raise ValueError(
                        "Muon only supports parameters with ndim >= 2; "
                        "optimize 1D parameters (biases, norms) with a "
                        "separate optimizer."
                    )

                g = p.grad
                state = self.state[p]

                if weight_decay != 0.0:
                    p.mul_(1 - lr * weight_decay)

                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]

                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf

                original_shape = update.shape
                if update.ndim > 2:
                    update = update.reshape(update.size(0), -1)

                update = zeropower_via_newtonschulz5(update, steps=ns_steps)

                # Scale so the update's RMS entry magnitude stays ~constant
                # across matrix aspect ratios, matching the original Muon.
                scale = max(1.0, update.size(-2) / update.size(-1)) ** 0.5
                update = update.reshape(original_shape) * scale

                p.add_(update, alpha=-lr)

        return loss
