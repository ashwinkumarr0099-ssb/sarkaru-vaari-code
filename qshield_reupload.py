"""Two-layer, four-qubit RY circuit with a trainable readout.

All gates have real matrices. Simulate the 16 amplitudes directly in PyTorch
for batched training. test_experiments checks against PennyLane default.qubit.
"""
import numpy as np
import torch
from torch import nn


def features(rows):
    """Original inputs and four deterministic summaries, with no extra telemetry."""
    d, n, b, r = np.asarray(rows, dtype=float).T
    with np.errstate(over="ignore", invalid="ignore"):
        total = np.maximum(n, np.rint(d * r) + 1)
        result = np.column_stack((d, n, b, r, b / np.maximum(n, 1), total - n,
                                  n / total, b / np.maximum(d, 1e-6)))
    if not np.isfinite(result).all():
        raise ValueError("Traffic features exceed the supported numeric range.")
    return result


def fit_map(x):
    """Quantile knots and mid-ranks for repeated values, fitted on training only."""
    ranks = np.linspace(0, 1, 129)
    knots = []
    for col in x.T:
        values, idx, count = np.unique(np.quantile(col, ranks), return_index=True,
                                       return_counts=True)
        knots.append([values.tolist(), ((idx + (count - 1) / 2) / 128).tolist()])
    return knots


def encode(x, knots):
    columns = [np.interp(col, values, ranks) for col, (values, ranks) in zip(x.T, knots)]
    return torch.tensor(np.column_stack(columns), dtype=torch.float32).reshape(-1, 2, 4)


def _ring():
    # Big-endian wire order. Convert the forward basis permutation to gather indices.
    ids = np.arange(16)
    for wire in range(4):
        ids ^= ((ids >> (3 - wire)) & 1) << (3 - ((wire + 1) % 4))
    return torch.tensor(np.argsort(ids), dtype=torch.long)


class Reupload(nn.Module):
    def __init__(self, entangled=True):
        super().__init__()
        self.entangled = entangled
        self.register_buffer("ring", _ring(), persistent=False)
        self.scales = nn.Parameter(torch.full((2, 4), np.pi))
        self.offsets = nn.Parameter(torch.zeros(2, 4))
        self.readout = nn.Linear(16, 1)

    def probabilities(self, x):
        angles = (x * self.scales + self.offsets) / 2
        c, s = torch.cos(angles), torch.sin(angles)
        state = x.new_ones((len(x), 1))
        for i in range(4):
            v = torch.stack((c[:, 0, i], s[:, 0, i]), dim=1)
            state = (state[:, :, None] * v[:, None, :]).flatten(1)
        if self.entangled:
            state = state[:, self.ring]
        for i in range(4):
            a, b = state.reshape(-1, 2**i, 2, 2**(3-i)).unbind(2)
            co, si = c[:, 1, i, None, None], s[:, 1, i, None, None]
            state = torch.stack((co*a - si*b, si*a + co*b), dim=2).flatten(1)
        if self.entangled:
            state = state[:, self.ring]
        return state.square()

    def forward(self, x):
        return self.readout(self.probabilities(x)).flatten()


@torch.no_grad()
def evaluate(model, encoded):
    probs = torch.cat([model.probabilities(x) for x in encoded.split(4096)])
    return torch.sigmoid(model.readout(probs)).flatten().numpy(), probs.numpy()


def fit(encoded, labels, entangled):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = Reupload(entangled)
        generator = torch.Generator().set_state(torch.get_rng_state())
    opt = torch.optim.Adam(model.parameters(), lr=.06)
    targets = torch.tensor(labels, dtype=torch.float32)
    history = []
    for epoch in range(15):
        total = 0
        for ids in torch.randperm(len(labels), generator=generator).split(2048):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(encoded[ids]), targets[ids])
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        history.append(total / len(labels))
        if epoch in (0, 7, 14):
            print(f"ring={entangled} epoch={epoch+1} loss={history[-1]:.5f}", flush=True)
    return model.eval(), history


def restore(checkpoint):
    with torch.random.fork_rng(devices=[]):
        model = Reupload(checkpoint["entangled"])
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32)
                           for k, v in checkpoint["state"].items()})
    return model.eval()


def predict_checkpoint(rows, checkpoint):
    x = encode(features(rows), checkpoint["knots"])
    return evaluate(restore(checkpoint), x)[0]
