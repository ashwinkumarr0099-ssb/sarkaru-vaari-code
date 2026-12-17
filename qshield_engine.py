"""Small CPU reference pipeline for the two-person QShield demo."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

SEED = 42


def _read(path, n, features):
    frame = pd.read_csv(path, usecols=[*features, "label"])
    data = frame[[*features, "label"]].apply(pd.to_numeric, errors="raise").to_numpy(float)
    x, y = data[:, :-1], data[:, -1]
    if not np.isfinite(data).all() or (x < 0).any() or (x[:, 1:3] % 1).any():
        raise ValueError("Invalid traffic features in " + path.name)
    if set(y) != {0, 1}:
        raise ValueError("Both binary labels 0 and 1 are required in " + path.name)
    if len(y) > n:
        x, _, y, _ = train_test_split(x, y, train_size=n, stratify=y, random_state=SEED)
    if len(np.unique(y)) != 2:
        raise ValueError("Sample needs both classes. Increase the sample size.")
    return x, y.astype(int)


def _demo():
    # Artificial distributions for UI testing only. No security claims.
    rng = np.random.default_rng(SEED)
    y = rng.integers(2, size=700)
    dur = rng.lognormal(-1.2 - .6*y, 1.2)
    packets = rng.poisson(7 + 7*y) + 1
    size = packets * rng.integers(40, 1200, size=len(y))
    x = np.column_stack((dur, packets, size, (packets - 1) / dur))
    return (x[:500], y[:500]), (x[500:], y[500:])


def _vqc(x, y):
    import pennylane as qml
    import torch
    device = qml.device("default.qubit", wires=4)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs * np.pi, wires=range(4), rotation="Y")
        for layer in weights:
            for i in range(4):
                qml.Rot(*layer[i], wires=i)
            for i in range(4):
                qml.CNOT(wires=[i, (i + 1) % 4])
        return qml.expval(qml.PauliZ(0))

    rng = torch.Generator().manual_seed(SEED)
    weights = torch.nn.Parameter(torch.randn(2, 4, 3, generator=rng, dtype=torch.float64))
    optimizer = torch.optim.Adam([weights], lr=.05)
    inputs = torch.tensor(x, dtype=torch.float64)
    targets = torch.tensor(y, dtype=torch.float64)
    history = []
    for _ in range(15):
        optimizer.zero_grad()
        scores = (1 - circuit(inputs, weights)) / 2
        loss = torch.nn.functional.binary_cross_entropy(scores.clamp(1e-7, 1-1e-7), targets)
        loss.backward()
        optimizer.step()
        history.append(loss.item())

    @torch.no_grad()
    def predict(rows):
        return ((1 - circuit(torch.as_tensor(rows, dtype=torch.float64), weights)) / 2).numpy()
    return predict, history


def _measure(y, scores):
    if not np.isfinite(scores).all():
        raise RuntimeError("Nonfinite test predictions.")
    pred = scores >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(np.mean(pred == y)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                false_positive_rate=float(fp / (fp + tn)))


class Engine:
    def transform(self, rows):
        return self.scaler.transform(np.log1p(rows))

    def observations(self, values):
        notes = []
        for name, value, (low, high) in zip(self.features, values, self.bounds):
            if value < low or value > high:
                side = "below" if value < low else "above"
                notes.append(f"{name} is {side} the middle 90% of training values.")
        return notes or ["All four features fall within their training 5th–95th percentiles."]


def train(paths, features):
    if paths:
        (a, c), (b, e) = [_read(p, n, features) for p, n in zip(paths, (500, 200))]
    else:
        (a, c), (b, e) = _demo()
    engine = Engine()
    engine.features = features
    engine.train_size, engine.test, engine.y = len(a), b, e
    engine.bounds = np.percentile(a, [5, 95], axis=0).T
    engine.scaler = MinMaxScaler(clip=True).fit(np.log1p(a))
    x = engine.transform(a)
    vqc, engine.loss = _vqc(x, c)
    lr = LogisticRegression(max_iter=500).fit(x, c)
    rf = RandomForestClassifier(n_estimators=80, random_state=SEED).fit(x, c)
    engine.models = [vqc, lambda z: lr.predict_proba(z)[:, 1],
                     lambda z: rf.predict_proba(z)[:, 1]]
    engine.metrics = [_measure(e, predict(engine.transform(b))) for predict in engine.models]
    return engine
