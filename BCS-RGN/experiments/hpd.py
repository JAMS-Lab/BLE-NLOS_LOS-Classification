import torch

def log_hpd(r):
    r = r.to(torch.complex128)
    eig, u = torch.linalg.eigh((r + r.mH) / 2)
    if torch.any(eig <= 0):
        raise FloatingPointError(f'Nonpositive eigenvalue: {float(eig.min())}')
    return (u * eig.log().unsqueeze(-2) @ u.mH, eig)
