<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# Preregistration v2 upgrade — frozen before run

Deep review of v1 breaks and previous mechanisms (gate, archive,
carriers, diversity floor, interior optima / variable geometry,
sign-flip mirror, frame-first, specialist federation, abstention,
base rate, identity side channel). V2 asks what v1 left open:
can robustness be trained, does a relay carrier compound error,
does a held-out form join with few anchors, are anchor returns
concave, does a fair monolith (with form indicator) close the
specialist gap, does nonlinearity help, when is frame-first worth
its cost, does temporal averaging rescue slow forms, what does
consent revocation / partial consent measurably do, is abstention
calibrated, does collective averaging survive correlated noise,
does sequence order carry pattern meaning, how asymmetric is
cross-form reading, and do extra sensors help once anchors exist.

Same toy world as v1 (checks.py World). Seeds: base 41101, 41102
(fresh, disjoint from v1). Harder repair 41201, 41202: K=16,
noise x1.6, anchors halved. Same bars in repair, never moved.
FAILs kept and pinned. No prototype seeds used for v2 bars; bars
set from v1 magnitudes and mechanism logic before any v2 run.

Checks (bar = pass threshold, direction as written):
- U01 dropout-trained decoder (channel-zeroing augmentation) beats
  naive under half-channel dropout by >= 0.15
- U02 dropout training full-channel cost <= 0.05 (robustness cheap)
- U03 two-hop relay carrier still decodes >= shuffled null + 0.20
- U04 two-hop relay compounds error: relay <= one-hop - 0.03
- U05 held-out new form (unseen mixing, dims subset) with 3 anchors
  per class decodes >= private no-anchor + 0.15
- U06 held-out form anchor gain 3 -> 12 per class >= 0.05
- U07 anchor returns concave: gain 2->6 per class exceeds gain
  12->24 per class by >= 0.02
- U08 specialist decoders beat fair monolith (zero-pad + form
  one-hot indicator, equal total anchors) by >= 0.03
- U09 kernel-ridge (RBF) beats linear ridge under tanh-saturated
  expression by >= 0.03
- U10 frame-first recalibration at large drift (1.2 rad) gain >= 0.15
- U11 frame-first at small drift (0.3 rad) gain <= 0.08 (not worth
  its anchor cost when drift is small; DROP check)
- U12 temporal averaging (8 repeated slow-form expressions) beats
  single slow-form expression by >= 0.05
- U13 consent revocation: identity accuracy from common vector
  after side-channel removal <= 0.30 AND pattern accuracy drop
  vs side-channel-present decode <= 0.05
- U14 margin-confidence calibration: ECE of softmax(-dist/T),
  T fit on anchors, <= 0.10 on held-out test
- U15 abstention raises rare-pattern PPV at prevalence 0.01 by
  >= 0.05 at ~70% coverage
- U16 sign-flip detection from anchor fit correct >= 0.90 of trials
- U17 collective averaging of 8 independent expressions beats
  single by >= 0.08
- U18 correlated-noise collective averaging gain <= independent
  averaging gain - 0.03 (shared disturbance limits the crowd)
- U19 sequence order: ordered trajectory decode beats shuffled-
  order trajectory decode by >= 0.10
- U20 extra sensors once anchors exist: noise x0.4 gain <= 0.03
  (DROP check; anchors saturate the bottleneck)

Also reported, not gated: partial-consent gap (consented classes
vs non-consented classes), rich-to-poor source asymmetry,
efficiency ranking gain/cost, adversarial/null/equal-budget notes.

Classical toy only. No claim about consciousness, felt emotion,
love, gratitude, animals, plants, AI sentience, brains or nature.
Zero external replication.
