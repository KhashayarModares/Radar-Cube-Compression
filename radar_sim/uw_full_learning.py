"""The RADIal training of radial_full_learning.py on UW frames.

The policy, 21 commands, twelve rounds, bounds, prices, reward, credit, budget rule and optimizer are the very same code: this module
loads a private copy of radial_full_learning.py and gives it the UW tile map and codec. The RADIal module keeps its own geometry.

LABELS. UW labels hold range and angle but no Doppler. A label counts in training only with a robust detection inside its gate of
+-4 range and +-6 angle bins (radar_sim/uw_cfar_labels.py). It is tied to the strongest such detection of the original map, and from
there on it is treated like a RADIal label: it is lost if no decoded detection lies within two bins of that detection.

PRICE. The reward weighs bits against detections in each tile. A UW frame holds 30 times fewer robust detections per tile than a RADIal
cube (.21 on 224 training frames against 6.3), so the same price would buy far lower rates. The price range is the RADIal range divided
by 30, which keeps the balance between bits and detections and covers all six rates of AdaRadar.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

from . import radial_cap_codec as cap
from . import uw_cfar_labels as labelling
from . import uw_full_codec as full
from . import uw_ppo_physics as physics

spec = importlib.util.spec_from_file_location('radar_sim.uw_full_training', Path(__file__).with_name('radial_full_learning.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.full = full
base.cap = SimpleNamespace(tile_of=physics.tile_of, CAP_BPCS=cap.CAP_BPCS, snr_loss_db=cap.snr_loss_db)
base.GATE = (2, 2)  # around the detection a label is tied to
PRICE_SCALE = 1/30
base.PRICE_RANGE = tuple(p*PRICE_SCALE for p in base.PRICE_RANGE)
base.PRICE_LADDER = tuple(p*PRICE_SCALE for p in base.PRICE_LADDER)
if base.TILES != full.TILES or base.ROUNDS != 12 or base.N_ACTIONS != 21:
    raise ImportError('The shared training code does not fit the UW tile grid.')

NAMES, TILES, ROUNDS, RHO_RANGE, Q_RANGE = base.NAMES, base.TILES, base.ROUNDS, base.RHO_RANGE, base.Q_RANGE
PRICE_RANGE, PRICE_LADDER, DeltaPolicy, tuned = base.PRICE_RANGE, base.PRICE_LADDER, base.DeltaPolicy, base.tuned
raw_states, fit_features, scale_to_budget, train = base.raw_states, base.fit_features, base.scale_to_budget, base.train
v13 = cap.v13


def allocate(policy, fitted, table, features, budgets):
    """base.allocate on the UW price ladder; its default ladder was bound when the module was read."""
    return base.allocate(policy, fitted, table, features, budgets, ladder=PRICE_LADDER)


@torch.no_grad()
def anchors(bins, found, detector):
    """For each label with a robust detection inside its gate, the range-Doppler cell of the strongest such detection."""
    support = labelling.gated(bins, found) & found['stable'][None]
    some = support.any(1)
    if not bool(some.any()):
        return torch.zeros((0, 2), dtype=torch.int64, device=bins.device)
    points = found['points']
    score = detector['score'][points[:, 0], points[:, 1]]
    return points[torch.where(support, score[None], score.new_zeros(())).argmax(1)[some]]


class Case(base.Case):
    """One UW frame with everything that does not depend on the allocation."""

    def __init__(self, runtime, row, seed, features=True, cube=None):
        self.runtime, self.row, codec = runtime, row, runtime.codec
        self.cube = runtime.cube(row, cube)
        self.source = codec.prepare(self.cube, seed)
        self.original = runtime.receive(self.cube)
        detector, alpha = self.original['detector'], runtime.alpha
        self.found = labelling.peaks(self.original, alpha)
        self.label_bins = runtime.label_bins(row)
        self.bins = anchors(self.label_bins, self.found, detector)
        self.label_count = len(self.label_bins)
        self.features = codec.features(self.source, codec.feature_maps(self.original)) if features else None
        self.s0 = v13.peak_scores(detector)
        self.near0 = v13.neighbourhood_max(self.s0, v13.NMS_RADIUS, v13.NMS_RADIUS)
        self.stable0 = v13.stable_peaks(detector, alpha, base.MARGIN)
        self.robust, self.labels, self.valid = int(self.stable0.sum()), len(self.bins), detector['valid']
