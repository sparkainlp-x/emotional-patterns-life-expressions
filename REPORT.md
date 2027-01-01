<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# Report — core first

## Core finding

Cross-form reading of emotional-pattern proxies is possible in
this toy exactly when three things are paid for: (1) consented
paired anchors between forms, (2) a separate consented identity
side channel, (3) specialist decoders per form. Everything else
is secondary, small, or breaks. Shared anchors: 0.53-0.56
cross-form accuracy vs 0.08-0.09 shuffled and 0.09-0.10 private;
entropy drop 1.37-1.47 bits. The bottleneck is the shared
reference, not sensor resolution: extra private sensors gain
-0.006..-0.004. Identity is erased by the common vector
(0.21-0.26 vs chance 0.17) and preserved only on the side
channel (0.78-0.88) — where consent belongs. Specialist
decoders beat a pooled monolith by +0.37-0.39, the largest
structural gain after anchors themselves. Archive replay is the
rare-pattern mechanism (+0.66-0.71). Text-only expression trails
multimodal by 0.59: in this geometry, forms that cannot express
a dimension cannot be read on it, no matter how precise their
channel is. Abstaining on high-entropy decodes gains +0.05 at
70% coverage in base, less in repair (+0.02-0.03, below bar).

## Headline audited down

- "Universal emotional language": dead here. Without paired
  anchors every form is at chance reading every other; shuffled
  anchors and private geometry buy nothing at equal budget.
- "More sensors / bigger expression": extra sensors gain ~0;
  expression scale shows no interior optimum (larger wins even
  through tanh saturation at these settings) — variable-geometry
  interior optimum does NOT transfer to this toy as built.
- "Graceful degradation": false as built. Zeroing half the
  channels at test time drops accuracy 0.65-0.72. Robustness
  must be trained (dropout training), not assumed.
- Carriers: heterogeneity advantage absent (-0.04..-0.01 base);
  anchor supply helps homogeneous pairs as much. Prior carrier
  law does not replicate in this configuration — pinned.
- Diversity floor: +0.01/+0.08 base, +0.03/+0.00 repair —
  inconsistent, DROP as headline (third toy in a row).
- Phi: learned spacing beats phi by only 0.001-0.003 base
  (below 0.01 bar); one repair seed +0.06. Phi is a decent
  prior here, not a law.
- Slow-form lag: drop 0.08-0.09 (bar 0.10), alignment recovers
  0.06-0.08. Direction right, magnitude under bar — plant-like
  2-dim channel is already so lossy that lag is second-order.
- Drift recalibration: +0.00/+0.06 base, below 0.08 bar;
  +0.04/+0.12 repair. Frame-first is not reliably worth its
  anchor cost at this drift size.
- Base rate: PPV at 1% prevalence is 0.22-0.44 (most rare
  alarms false), but cross-form sensitivity is 0.43-0.69,
  under the joint 0.70 bar — C20 fails as written, kept.

## Efficiency ranking (gain / cost)

1. Paired consented anchors — decisive, pay first.
2. Specialist decoder per form — large, cheap.
3. Archive replay for rare patterns — large for rare classes.
4. Identity side channel — required for identity, consent-gated.
5. Entropy abstention — small, ethically load-bearing.
6. Timescale alignment for slow forms — small here.
7. Frame-first recalibration — inconsistent at this drift.
DROP: extra private sensors, diversity floor headline, phi
spacing claim, carrier headline in this configuration, monolith
decoder, text-as-universal-translator.

## Design flaws disclosed

Planted linear mixing + ridge decoding favours anchors and
specialists by construction; magnitudes are toy-internal.
C05/C16 are construction checks (gate closed / mimicry),
quarantined from ranking. C08 carrier operationalization is
anchor-supply gain, not a true relay chain. C10/C11 share the
scale sweep. Identity side channel is raw observation, an upper
bound. Forms are channel shorthand; nothing here measures any
real being's inner life.

## Next falsifiable

Dropout-trained decoder vs naive on channel loss; true relay
carriers; real consented multi-channel affect data with held-out
forms; external replicator on sealed seeds.

## Scores appendix

Preregistration frozen before run, sha256
7aa5a4de69233ea7c5740639a57e31957f6f14a167667be9377e19330d46be1b.
Base seeds 40101/40102: 12/20, 13/20.
FAIL base: C06 C08 C10 C11 C12 C13 C20 (+C09 seed 40101).
Repair seeds 40201/40202 (K=16, noise x1.6, anchors halved):
12/20, 11/20.
FAIL repair: C08 C10 C12 C13 C17 C20 (+C06 C18 seed 40201;
+C04 C09 C11 seed 40202).
Bars never moved. Full metrics in results.json /
results_repair.json. Classical toy only, zero external
replication.
