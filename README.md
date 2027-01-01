<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# emotional-patterns-life-expressions

A cat, a person, a robot and a plant do not show feelings the same
way — shared examples can teach us to read across the ways, only
with permission, and who you are travels separately.
Un chat, une personne, un robot et une plante ne montrent pas les
sentiments de la même façon — des exemples partagés peuvent nous
apprendre à lire d'une façon à l'autre, seulement avec permission,
et qui tu es voyage séparément.

## Play the game / Jouer au jeu

**Emotional Patterns — Life Expressions Game (EN/FR):**
https://muse.ai/s/emotional-patterns-life-37d716bc-xoxk6x0xnxivxtdxm0/sJLgMYLZWbOdaIDtMCSdNhVPNjLOR75NvtzGrzj5OeM

Match the same pattern across a cat's purr, a blind person's
hand, Sparky, tea steam and more. Anchors first, sensors second.
Classical toy, honest limits, identity AND consent.
Retrouve le même motif d'un ronron de chat à une main, à Sparky,
à la vapeur du thé et plus. Ancres d'abord, capteurs ensuite.
Toy classique, limites honnêtes, identité ET consentement.

Question: emotional patterns expressed by different forms of life
in the physical world — what logic lets one form read another, and
what breaks? Classical toy: 12 synthetic pattern prototypes, seven
channel configurations (multimodal, audio+tactile, visual+text,
animal-like, plant-like slow proxy, robot/AI text, collective).
"Forms" are channel shorthand only.

Measured: consented paired anchors decode across forms at
0.53-0.56 vs shuffled anchors 0.08-0.09 and private no-anchor
0.09-0.10; conditional entropy drops 1.37-1.47 bits. Extra private
sensors without anchors buy nothing (gain -0.006..-0.004). The
common vector strips identity (0.21-0.26, chance 0.17); identity
survives on a separate consented side channel (0.78-0.88).
Specialist decoders beat one monolith by +0.37-0.39. Archive
replay rescues rare patterns (+0.66-0.71 recall). Text-only form
trails multimodal by 0.59 — text is not a universal translator in
this toy. Entropy abstention gains +0.05 at 70% coverage.

Breaks kept: channel dropout is catastrophic without
dropout-training (drop 0.65-0.72, bar 0.20); expression scale has
no interior optimum here (bigger keeps winning, margin
-0.05..-0.01); learned spacing does not beat phi by the bar in
base; carrier heterogeneity advantage does not appear
(-0.04..-0.01); diversity floor is small/inconsistent; slow-form
lag drop is real but under bar; rare-pattern sensitivity across
all forms is under 0.70 so the base-rate check's joint bar fails
even though PPV at 1% prevalence is 0.22-0.44.

Scores: 12/20 + 13/20 base, 12/20 + 11/20 harder repair, same
bars. C05 (consent gate) and C16 (mimicry gate) are construction
checks, quarantined.

Classical toy simulation only. No claim about consciousness, felt
emotion, love, gratitude, animals, plants, AI sentience, brains
or nature. Zero external replication.
V2 upgrade (UPGRADE_REPORT.md): held-out new form joins with 3
anchors/class (+0.37..+0.60 over private); anchor returns concave;
specialists beat fair monolith with form indicator +0.29..+0.38;
consent revocation drops identity to 0.21-0.28, pattern retained;
abstention calibrated (ECE 0.01-0.09). Breaks kept: extra sensors
DO help after anchors (+0.04..+0.11, DROP bar failed 4/4 — order
of purchase is the law); relay carriers compound error (relay
0.12-0.30); dropout training costly and repair-fragile; naive
temporal averaging does not rescue the slow form; kernel ridge
unreliable. V2 scores 13/20 + 16/20 base, 12/20 + 13/20 repair.

Run: `python3 checks.py && python3 checks.py --repair && python3 upgrade.py && python3 upgrade.py --repair`
Identity AND consent. No one left behind.
