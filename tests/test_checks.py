# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from checks import World, cross_form_acc, FORMS
import numpy as np

def test_world_shapes():
    w = World(1)
    X = w.express("plant_like", np.zeros(5, int), rng=np.random.default_rng(0))
    assert X.shape == (5, 2)

def test_shared_beats_shuffled():
    w = World(2); rng = np.random.default_rng(3)
    shared, _ = cross_form_acc(w, 12, rng, pairs=[("multimodal", "collective")])
    shuffled, _ = cross_form_acc(w, 12, rng, shuffle=True,
                                 pairs=[("multimodal", "collective")])
    assert shared > shuffled + 0.2

def test_forms_present():
    assert len(FORMS) == 7
