"""Checks for the fast circuit, validation split logic and saved experiments."""
import json
from pathlib import Path
import unittest

import numpy as np
import pennylane as qml
import torch

from qshield_reupload import Reupload, encode, features, fit_map, predict_checkpoint
from run_experiments import choose_threshold


class CircuitTests(unittest.TestCase):
    def test_pennylane_equivalence(self):
        rng = np.random.default_rng(8)
        for ring in (False, True):
            model = Reupload(ring).double()
            x = torch.tensor(rng.random((6, 2, 4)), dtype=torch.float64)
            with torch.no_grad():
                model.offsets.copy_(torch.tensor(rng.normal(size=(2, 4))))
                model.scales.copy_(torch.tensor(rng.normal(size=(2, 4))))
            angles = (model.scales * x + model.offsets).detach().numpy()

            @qml.qnode(qml.device("default.qubit", wires=4))
            def reference(angles):
                for layer in angles:
                    for wire in range(4):
                        qml.RY(layer[wire], wires=wire)
                    if ring:
                        for wire in range(4):
                            qml.CNOT(wires=[wire, (wire + 1) % 4])
                return qml.probs(wires=range(4))

            expected = np.stack([reference(row) for row in angles])
            np.testing.assert_allclose(model.probabilities(x).detach(), expected, atol=1e-12)
            model(x).sum().backward()
            for param in model.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(float(param.grad.abs().sum()), 0.)

    def test_feature_bounds_and_checkpoint(self):
        z = features([[0., 0, 0, 0.], [0., 1, 28, 0.], [2., 4, 800, 2.]])
        knots = fit_map(z)
        t = encode(z, knots)
        self.assertTrue(torch.isfinite(t).all() and (t >= 0).all() and (t <= 1).all())
        m = Reupload()
        ck = dict(knots=knots, entangled=True, state={k: w.tolist() for k,w in m.state_dict().items()})
        np.testing.assert_allclose(predict_checkpoint(z[:, :4], ck),
                                   torch.sigmoid(m(t)).detach().numpy(), atol=1e-6)

    def test_threshold(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(choose_threshold(y, np.array([.1, .6, .7, .8])), .7)

    def test_report(self):
        path = Path(__file__).with_name("experiments.json")
        if not path.exists():
            self.skipTest("Experiments not yet exported")
        doc = json.loads(path.read_text())
        for part, n, attacks in [("standard", 175341, 45332), ("family_holdout", 141948, 11132)]:
            run = doc[part]
            self.assertEqual(run["fit"] + run["validation"], n)
            self.assertEqual(run["test_attacks"], attacks)
            for result in run["models"].values():
                counts = result["test"]
                self.assertEqual(counts["tn"] + counts["fp"], 37000)
                self.assertEqual(counts["tp"] + counts["fn"], attacks)
                self.assertAlmostEqual((counts["tp"] + counts["tn"]) / run["test"], counts["accuracy"])
