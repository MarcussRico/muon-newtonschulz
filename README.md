# muon-newtonschulz

A small, self-contained PyTorch implementation of **Newton-Schulz orthogonalization**
for the **Muon** optimizer (MomentUm Orthogonalized by Newton-Schulz).

Muon replaces the raw SGD-momentum update for 2D+ parameter matrices with the
nearest semi-orthogonal matrix (in Frobenius norm), computed cheaply via a
quintic Newton-Schulz iteration instead of an exact SVD.

## Why orthogonalize the update?

For a weight matrix update `G`, let `G = U S V^T` be its SVD. Orthogonalizing
`G` means replacing it with `U V^T` — same left/right singular directions,
but every singular value driven to 1. Empirically this keeps update
magnitude roughly uniform across all directions in the matrix, which
improves optimization stability and speed for hidden-layer weight matrices
in neural networks, compared to raw (or Adam-normalized) gradients whose
updates are often dominated by a few directions.

Computing an exact SVD every step is too slow. Instead, Newton-Schulz uses
the iteration:

```
X_{t+1} = a * X_t + b * X_t (X_t^T X_t) + c * X_t (X_t^T X_t)^2
```

starting from `X_0 = G / ||G||_F`, with quintic coefficients `(a, b, c) =
(3.4445, -4.7750, 2.0315)` chosen so singular values are pulled into a tight
band around 1 within a handful of iterations (5 by default), without ever
computing a matrix inverse or SVD. The iteration does not converge to
*exact* orthogonality — the coefficients trade a small steady-state error
(singular values roughly in `[0.7, 1.15]`) for much faster convergence from
small singular values, which is what matters for optimizer stability.

## Usage

```python
import torch
from muon import Muon

model = torch.nn.Linear(512, 512)

# Use Muon for 2D+ hidden-layer weights; use AdamW (or similar) for
# embeddings, the output head, and 1D parameters (biases, norms).
optimizer = Muon(model.parameters(), lr=2e-2, momentum=0.95, ns_steps=5)

for step in range(100):
    optimizer.zero_grad()
    loss = model(torch.randn(32, 512)).pow(2).mean()
    loss.backward()
    optimizer.step()
```

You can also use the orthogonalization primitive on its own:

```python
from muon import zeropower_via_newtonschulz5

X = zeropower_via_newtonschulz5(G, steps=5)  # G: any 2D (or batched) tensor
```

## Files

- `muon.py` — `zeropower_via_newtonschulz5` and the `Muon` optimizer class.
- `test_muon.py` — numerical tests: orthogonality of the Newton-Schulz
  output on square/tall/wide matrices, and a sanity check that `Muon.step`
  reduces a toy loss.

## Reference

This implementation follows the approach popularized by Keller Jordan's
Muon optimizer (https://github.com/KellerJordan/Muon).

## License

MIT
