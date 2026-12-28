# BCS-RGN

This PyTorch implementation covers signal preprocessing, the BCS-RGN
architecture and the joint loss for BLE Channel Sounding LOS/NLOS
classification. The model has 33,168 trainable parameters. Training loops,
experiment scripts and pretrained weights are excluded.

## Quick start

Run `python -m pip install -r requirements.txt` in this directory.
The following example checks the forward pass with five synthetic frames
and random weights.

```python
import numpy as np
import torch
from bcs_rgn import BCSRGN, build_input, cfr_windows

iq = np.random.default_rng(0).standard_normal((5 * 16, 79))
v = build_input(cfr_windows(iq))
model = BCSRGN().eval()
with torch.no_grad():
    logits = model(v)
print(logits.shape)  # torch.Size([1, 2])
```

Process each acquisition block separately. Each frame has 79 tone columns
and four rows per path in the order initiator I, initiator Q, reflector I,
reflector Q. For a block of T frames, the batch size B is T − 4.

| Function | Input | Output |
| --- | --- | --- |
| `cfr_windows` | I/Q block `[16*T, 79]` | Complex CFR windows `[B, 4, 5, 79]` |
| `build_input` | CFR windows | Complex64 frequency slices `[B, 15, 63]` |
| `model` | Frequency slices | Logits `[B, 2]` in LOS, NLOS order |

## Joint loss

The [joint loss](bcs_rgn/loss.py) combines cross-entropy with the mean
unsquared Log-Euclidean distance between each sample's true-class
Riemannian module (RM) estimate and the corresponding training class mean.
The default distance weight is 0.01.

- `fit_log_centers(v_train, labels)` computes the two class means in log
  coordinates, shape `[2, 15, 15]`. Use only training samples, with both
  classes present and labels of type `torch.long` (0 for LOS, 1 for NLOS).
- `model(v, return_rm_logs=True)` returns logits and the matrix logarithms
  of both RM estimates, shape `[B, 2, 15, 15]`.
- `joint_loss(logits, rm_logs, labels, log_centers, alpha=0.01)` returns a
  scalar. The [matrix logarithm](bcs_rgn/geometry.py) uses an analytic
  Fréchet derivative for backpropagation.

Inference requires only `model(v)`. Labels and class means enter the loss only.
