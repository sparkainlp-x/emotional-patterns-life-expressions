<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# Upgrade v2 report — core first

5yo EN: practising with a missing channel helps a little, passing
the message through a middle friend loses a lot, and a brand-new
kind of being can join with only a few shared examples — but
better ears only help after the shared examples exist.
5yo FR: s'entraîner avec un canal manquant aide un peu, passer le
message par un ami du milieu perd beaucoup, et un être tout
nouveau peut se joindre avec quelques exemples partagés — mais de
meilleures oreilles n'aident qu'après les exemples partagés.

## Core finding

V1's bottleneck law survives and sharpens. A held-out new form
joins with only 3 anchors per class (decode +0.37..+0.60 over
private no-anchor, U05 pass 4/4), anchor returns are concave
(U07 pass 4/4: early anchors buy most), and specialist decoders
still beat a *fair* monolith with form indicator by +0.29..+0.38
(U08 pass 4/4 — the v1 specialist gap was not a padding artifact).
Consent is measurable geometry: revoking the identity side
channel drops identity reading to 0.21-0.28 while pattern reading
is retained (U13 pass 4/4, pattern clause partly by construction),
and partial consent leaves a 0.32-0.46 accuracy gap between
consented and non-consented pattern classes (reported, not gated).
Source asymmetry is huge (multimodal source beats plant-like
source by 0.81-0.86): who expresses matters more than who reads,
in this geometry. Abstention is calibrated (ECE 0.01-0.09, U14
pass 4/4) and raises rare-pattern PPV (U15 pass 3/4).

## Headline audited down — breaks kept and pinned

- Extra sensors: v1 DROP reverses once anchors exist. Noise x0.4
  gains +0.04..+0.05 base and +0.11 repair, above the 0.03 DROP
  bar in all 4 seed sets (U20 FAIL 4/4). Sensors without anchors
  buy nothing; sensors *after* anchors buy real accuracy. Order
  of purchase is the law, not "sensors never help".
- Relay carriers compound error hard: two-hop relay accuracy
  0.12-0.30, one-hop minus relay 0.07-0.19 (U04 pass 4/4), and
  relay beats its shuffled null by the 0.20 bar in only 1/4 sets
  (U03 FAIL 3/4). A carrier chain is a lossy telephone here, not
  a free bridge. Carrier headline DROP again in this form.
- Dropout robustness can be trained but is not cheap and fades
  in repair: gain +0.23/+0.15 base, +0.09/+0.01 repair (U01 pass
  1/4 at bar 0.15); full-channel cost 0.05-0.08 (U02 pass 1/4).
- Temporal averaging does NOT rescue the slow form: gain
  -0.02..+0.04, U12 FAIL 4/4. Averaging lag-contaminated
  expressions shrinks the signal toward the prototype mean;
  the decoder was trained on single expressions. Slow-form
  reading needs lag-aware training, not naive averaging.
- Kernel ridge under saturation: -0.04..+0.07, U09 pass 1/4.
  Nonlinearity is not reliably worth it here. DROP as headline.
- Held-out anchor gain 3->12 is small (0.01-0.10, U06 pass 1/4):
  few anchors already capture most of the join; more anchors
  for a new form have weak marginal value in this toy.
- Sign-flip detection is seed-fragile: 1.00 in 3 sets, 0.33 in
  seed 41101 (U16 FAIL there, pinned). Mirror calibration needs
  a detection step that can itself break.
- Frame-first is worth it only when drift is large: large-drift
  gain +0.11..+0.41 (U10 pass 3/4), small-drift gain -0.01..+0.05
  under bar (U11 pass 4/4). Pay for recalibration by measured
  drift size, not by habit.

## Design flaws disclosed

Collective averaging gains (+0.30..+0.37, U17/U18 pass 4/4) are
inflated by injected extra noise (scale 0.30) that averaging
cancels by construction; direction (correlated noise limits the
crowd, penalty 0.16-0.29) is the finding, magnitude is not.
Sequence-order gain (+0.72..+0.81, U19 pass 4/4) is partly
construction: shuffled trajectories share the same step multiset
across neighbouring classes. U13 pattern-retention clause is
partly construction (pattern decode never used the side channel).
Dropout augmentation uses 3x training rows from the same anchors
(compute, not new consented data). Planted linear mixing favours
anchors and specialists; magnitudes are toy-internal.

## Efficiency ranking (gain / cost), v2 update

1. First paired consented anchors, incl. for a new form — pay first.
2. Specialist decoder per form — large, cheap, survives fair test.
3. Better sensors / lower noise — only after anchors exist.
4. Calibrated abstention — small gain, ethically load-bearing.
5. Frame-first recalibration — only at large measured drift.
6. Dropout training — real but costly, repair-fragile.
DROP: relay-carrier chains as bridges, naive temporal averaging
for slow forms, kernel nonlinearity headline, monolith decoder,
extra anchors past concavity knee, sensors before anchors.

## Next falsifiable

Lag-aware decoder training for slow forms vs naive averaging;
relay with error-correction / anchor refresh at the carrier vs
plain relay; dropout training at equal compute in repair regime;
real consented multi-channel affect data with held-out forms;
external replicator on sealed seeds.

## Scores appendix

Preregistration v2 frozen before run, sha256
3a6e0143ce1dabf9eae8acb119df09be56ea44e81f411e4852b55ded1ff33241.
Base seeds 41101/41102: 13/20, 16/20.
FAIL base: 41101 U02 U06 U09 U10 U12 U16 U20;
41102 U01 U03 U12 U20.
Repair seeds 41201/41202 (K=16, noise x1.6, anchors halved):
12/20, 13/20.
FAIL repair: 41201 U01 U02 U03 U06 U09 U12 U15 U20;
41202 U01 U02 U03 U06 U09 U12 U20.
Bars never moved. Full metrics in results_v2.json /
results_v2_repair.json. Classical toy only, zero external
replication. No claim about consciousness, felt emotion, love,
gratitude, animals, plants, AI sentience, brains or nature.
