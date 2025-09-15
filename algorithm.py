import torch

def hoyer_projection_torch_optimized(x, L1, L2, tol=1e-9, max_iter=100):
    """Optimized Hoyer projection with a reduced max_iter."""
    n = x.size(0)
    s = x + (L1 - torch.sum(x)) / n
    zero_mask = torch.zeros(n, dtype=torch.bool, device=x.detyvice)

    for _ in range(max_iter):
        num_active = n - torch.sum(zero_mask)
        m = torch.zeros_like(x)
        if num_active > 0:
            m[~zero_mask] = L1 / num_active

        d = s - m
        dnorm2 = torch.dot(d, d)

        if dnorm2 < tol:
            s = m
        else:
            mdotd = torch.dot(m, d)
            mnorm2 = torch.dot(m, m)
            A = dnorm2
            B = 2 * mdotd
            C = mnorm2 - L2**2
            disc = B**2 - 4 * A * C
            disc.clamp_(min=0)
            alpha = (-B + torch.sqrt(disc)) / (2 * A)
            s = m + alpha * d

        if torch.all(s >= -tol):
            return torch.clamp(s, min=0)

        zero_mask[s < 0] = True
        s[zero_mask] = 0

        num_active = n - torch.sum(zero_mask)
        if num_active > 0:
            c = (torch.sum(s) - L1) / num_active
            s[~zero_mask] -= c
        else:
            return torch.clamp(s, min=0)

    return torch.clamp(s, min=0)

def project_columns_torch_optimized(W, sparsity, tol=1e-9):
    for j in range(W.shape[1]):
        w = W[:, j]
        if torch.all(w == 0): continue
        L2 = torch.linalg.norm(w)
        if L2 < tol: continue
        sqrt_n = torch.sqrt(torch.tensor(W.shape[0], device=W.device, dtype=torch.float32))
        L1 = (sqrt_n - (sqrt_n - 1) * sparsity) * L2
        W[:, j] = hoyer_projection_torch_optimized(w, L1, L2)
    return W

def project_rows_torch_optimized(H, sparsity, tol=1e-9):
    for i in range(H.shape[0]):
        h = H[i, :]
        if torch.all(h == 0): continue
        L2 = torch.linalg.norm(h)
        if L2 < tol: continue
        sqrt_n = torch.sqrt(torch.tensor(H.shape[1], device=H.device, dtype=torch.float32))
        L1 = (sqrt_n - (sqrt_n - 1) * sparsity) * L2
        H[i, :] = hoyer_projection_torch_optimized(h, L1, L2)
    return H

def run_nmf_hoyer(V, rank, max_iter, sparsity_W, sparsity_H, loss, device):
    """Performs Non-negative Matrix Factorization using the Hoyer projection."""
    m, n = V.shape
    W = torch.rand(m, rank, device=device)
    H = torch.rand(rank, n, device=device)
    V = V.to(device)
    for it in range(max_iter):
        WtV = W.T @ V
        WtWH = W.T @ W @ H
        H *= WtV / (WtWH + 1e-9)
        H = project_rows_torch_optimized(H, sparsity_H)
        
        VHt = V @ H.T
        WHHt = W @ (H @ H.T)
        W *= VHt / (WHHt + 1e-9)
        W = project_columns_torch_optimized(W, sparsity_W)

        if it % 50 == 0:
            err = torch.linalg.norm(V - (W @ H))
            print(f"Iter {it}: error={err.item():.4f}")

    return W.cpu().numpy(), H.cpu().numpy()
