<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# Preregistration — frozen before run

Toy: K=12 latent emotional-pattern prototypes in D=6
(valence/arousal/approach/social/certainty/tempo proxy axes,
synthetic). Seven channel configurations ("forms"): multimodal,
audio_tactile, visual_text, animal_like, plant_like, robot_text,
collective. Each form expresses a pattern through its own random
mixing matrix over its available channels plus noise and a style
(identity) offset. Decoder: ridge map learned from consented
paired anchors (same pattern, both forms) into the shared latent
space; nearest-prototype decode. Private/shuffled/unsupervised
nulls at equal budget.

Seed sets: base 40101, 40102 (fresh, disjoint). Harder repair
40201, 40202: K=16, noise x1.6, anchors halved, drift added.
Same bars, never moved. FAILs kept and pinned.

Checks (bar = pass threshold, direction as written):
- C01 shared-anchor cross-form accuracy >= private-shuffled + 0.25
- C02 conditional entropy H(pattern|decode) drop >= 0.8 bits vs private
- C03 extra private sensors, no anchors: gain <= 0.05 (DROP check)
- C04 identity: common-vector identity acc <= 0.45 AND separate
  consented side-channel identity acc >= 0.55
- C05 consent gate closed => transfer accuracy at chance <= 0.15
  [INV construction, quarantined from ranking]
- C06 frame-first recalibration under drift gain >= 0.08
- C07 archive rare-pattern recall gain >= 0.10
- C08 carriers: heterogeneous gain >= homogeneous gain + 0.03
- C09 diversity floor gain >= 0.02
- C10 expression scale: interior optimum beats both extremes >= 0.02
- C11 learned spacing beats phi spacing >= 0.01
- C12 slow-form lag: unaligned drop >= 0.10 AND alignment
  recovery >= 0.05
- C13 one-channel dropout, multimodal: accuracy drop <= 0.20
- C14 text-only form vs multimodal on non-text patterns:
  multimodal advantage >= 0.15
- C15 equal budget: anchors beat extra sensors >= 0.15
- C16 mimicry: spoof acceptance with identity+consent gate
  <= 0.10 [INV construction, quarantined]
- C17 entropy abstention at ~0.70 coverage: accuracy gain >= 0.05
- C18 valence sign-flip: transfer drop >= 0.25 AND mirror
  calibration recovers >= 0.10
- C19 specialist decoders beat monolith >= 0.03
- C20 rare pattern prevalence 0.01: PPV <= 0.50 despite
  sensitivity >= 0.70 (base-rate check)

Efficiency ranking by gain/cost reported; small gains DROP.
Adversarial/null/equal-budget: shuffled anchors, random codebook,
extra-sensor equal budget, mimicry, sign-flip.
Classical toy only. No claim about consciousness, felt emotion,
animals, plants, AI, brains or nature. Zero external replication.
