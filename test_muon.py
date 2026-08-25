import torch

from muon import Muon, zeropower_via_newtonschulz5


def test_newtonschulz_orthogonalizes_square_matrix():
    # The quintic Newton-Schulz iteration used by Muon does not converge to
    # *exact* orthogonality (singular values -> 1); its coefficients are
    # tuned to pull the whole spectrum into a tight band around 1 within a
    # few steps, which is what we check here.
    torch.manual_seed(0)
    G = torch.randn(64, 64, dtype=torch.float32)
    X = zeropower_via_newtonschulz5(G, steps=10).float()
    sv = torch.linalg.svdvals(X)
    assert sv.min().item() > 0.5, f"singular values collapsed: min={sv.min().item()}"
    assert sv.max().item() < 1.5, f"singular values exploded: max={sv.max().item()}"


def test_newtonschulz_handles_tall_and_wide():
    torch.manual_seed(0)
    for shape in [(128, 32), (32, 128)]:
        G = torch.randn(*shape, dtype=torch.float32)
        X = zeropower_via_newtonschulz5(G, steps=10)
        assert X.shape == G.shape
        sv = torch.linalg.svdvals(X.float())
        assert sv.min().item() > 0.5, f"singular values collapsed for shape {shape}"
        assert sv.max().item() < 1.5, f"singular values exploded for shape {shape}"


def test_muon_step_reduces_simple_loss():
    torch.manual_seed(0)
    W = torch.nn.Parameter(torch.randn(16, 16))
    target = torch.eye(16)

    opt = Muon([W], lr=0.1, momentum=0.9, ns_steps=5)

    losses = []
    for _ in range(20):
        opt.zero_grad()
        loss = ((W @ W.T) - target).pow(2).mean()
        loss.backward()
        losses.append(loss.item())
        opt.step()

    assert losses[-1] < losses[0]


if __name__ == "__main__":
    test_newtonschulz_orthogonalizes_square_matrix()
    test_newtonschulz_handles_tall_and_wide()
    test_muon_step_reduces_simple_loss()
    print("all tests passed")
