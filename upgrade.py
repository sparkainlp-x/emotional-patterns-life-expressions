# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""V2 upgrade checks. Classical toy only; see PREREG_V2_UPGRADE.md
(frozen before run). No claim about consciousness, felt emotion,
animals, plants, AI, brains or nature. Zero external replication.
Run: python3 upgrade.py [--repair]"""
import argparse, json
import numpy as np
from checks import (World, FORMS, N_ID, D, ridge, apply_ridge, decode,
                    anchors, form_acc, private_acc)

def train_dec(w, form, per, rng, dropout_aug=False, **kw):
    Xa, ya = anchors(w, form, per, rng, **kw)
    if dropout_aug:
        Xe = Xa.copy(); Xe[:, ::2] = 0
        Xo = Xa.copy(); Xo[:, 1::2] = 0
        Xa = np.vstack([Xa, Xe, Xo]); ya = np.tile(ya, 3)
    return ridge(Xa, w.P[ya])

def eval_dec(w, form, W, rng, n=1500, dropout=False, **kw):
    yt = rng.integers(0, w.K, size=n)
    X = w.express(form, yt, rng.integers(0, N_ID, size=n), rng=rng, **kw)
    if dropout:
        X = X.copy(); X[:, ::2] = 0
    pred, d = decode(w.P, apply_ridge(W, X))
    return float((pred == yt).mean()), yt, pred, d

def express_latent(w, form, Z, rng):
    m, noise, dims, lag = FORMS[form]
    return Z @ w.A[form].T + rng.normal(
        scale=noise * w.ns, size=(len(Z), m))

def run_seed(seed, repair=False):
    K = 16 if repair else 12
    ns = 1.6 if repair else 1.0
    per = 6 if repair else 12
    w = World(seed, K=K, noise_scale=ns)
    rng = np.random.default_rng(seed + 888)
    m = {}

    # U01/U02 dropout training
    W_naive = train_dec(w, "multimodal", per, rng)
    W_drop = train_dec(w, "multimodal", per, rng, dropout_aug=True)
    naive_drop = eval_dec(w, "multimodal", W_naive, rng, dropout=True)[0]
    drop_drop = eval_dec(w, "multimodal", W_drop, rng, dropout=True)[0]
    naive_full = eval_dec(w, "multimodal", W_naive, rng)[0]
    drop_full = eval_dec(w, "multimodal", W_drop, rng)[0]
    m["dropout_train_gain"] = drop_drop - naive_drop
    m["dropout_train_cost"] = naive_full - drop_full
    m["naive_dropout_acc"] = naive_drop

    # U03/U04 relay carrier animal -> visual, vs one-hop and shuffled
    W_an = train_dec(w, "animal_like", per, rng)
    W_vi = train_dec(w, "visual_text", per, rng)
    Xa, ya = anchors(w, "animal_like", per, rng)
    W_sh = ridge(Xa, w.P[rng.permutation(ya)])
    n = 1500
    yt = rng.integers(0, K, size=n)
    X = w.express("animal_like", yt, rng.integers(0, N_ID, size=n), rng=rng)
    one_hop = float((decode(w.P, apply_ridge(W_an, X))[0] == yt).mean())
    Z1 = apply_ridge(W_an, X)
    X2 = express_latent(w, "visual_text", Z1, rng)
    relay = float((decode(w.P, apply_ridge(W_vi, X2))[0] == yt).mean())
    Zsh = apply_ridge(W_sh, X)
    X2sh = express_latent(w, "visual_text", Zsh, rng)
    relay_sh = float((decode(w.P, apply_ridge(W_vi, X2sh))[0] == yt).mean())
    m["relay_minus_shuffled"] = relay - relay_sh
    m["one_hop_minus_relay"] = one_hop - relay
    m["relay_acc"] = relay

    # U05/U06 held-out new form
    A_new = np.zeros((6, D)); dims = [0, 1, 2, 4]
    A_new[:, dims] = rng.normal(size=(6, len(dims)))
    A_new /= np.linalg.norm(A_new, axis=1, keepdims=True) + 1e-9
    B_new = rng.normal(size=(6, 4)); B_new /= np.linalg.norm(B_new, axis=1, keepdims=True)
    def express_new(labels, ids):
        return (w.P[labels] @ A_new.T + w.styles[ids] @ B_new.T
                + rng.normal(scale=0.25 * ns, size=(len(labels), 6)))
    def new_form_acc(per_class):
        labels = np.repeat(np.arange(K), per_class)
        Xa = express_new(labels, rng.integers(0, N_ID, size=len(labels)))
        W = ridge(Xa, w.P[labels])
        yt = rng.integers(0, K, size=1500)
        Xt = express_new(yt, rng.integers(0, N_ID, size=1500))
        return float((decode(w.P, apply_ridge(W, Xt))[0] == yt).mean())
    acc3, acc12 = new_form_acc(3), new_form_acc(12)
    yt = rng.integers(0, K, size=1500)
    Xp = express_new(yt, rng.integers(0, N_ID, size=1500))
    Zp = np.zeros((1500, D)); Zp[:, :D] = Xp[:, :D]
    priv_new = float((decode(w.P, Zp)[0] == yt).mean())
    m["heldout3_minus_private"] = acc3 - priv_new
    m["heldout_anchor_gain"] = acc12 - acc3

    # U07 anchor concavity
    a2 = form_acc(w, "audio_tactile", 2, rng)[0]
    a6 = form_acc(w, "audio_tactile", 6, rng)[0]
    a12 = form_acc(w, "audio_tactile", 12, rng)[0]
    a24 = form_acc(w, "audio_tactile", 24, rng)[0]
    m["anchor_concavity"] = (a6 - a2) - (a24 - a12)
    m["anchor_accs"] = a24

    # U08 fair monolith with form indicator
    forms = list(FORMS); max_m = max(v[0] for v in FORMS.values())
    def pad_ind(X, fi):
        Z = np.zeros((len(X), max_m + len(forms)))
        Z[:, :X.shape[1]] = X; Z[:, max_m + fi] = 1.0
        return Z
    Xall, yall = [], []
    for fi, f in enumerate(forms):
        Xa, ya = anchors(w, f, per, rng)
        Xall.append(pad_ind(Xa, fi)); yall.append(ya)
    Wmono = ridge(np.vstack(Xall), w.P[np.concatenate(yall)])
    mono_accs, spec_accs = [], []
    for fi, f in enumerate(forms):
        yt = rng.integers(0, K, size=800)
        X = w.express(f, yt, rng.integers(0, N_ID, size=800), rng=rng)
        mono_accs.append(float((decode(
            w.P, apply_ridge(Wmono, pad_ind(X, fi)))[0] == yt).mean()))
        spec_accs.append(form_acc(w, f, per, rng, n_test=800)[0])
    m["specialist_minus_fair_monolith"] = float(
        np.mean(spec_accs) - np.mean(mono_accs))

    # U09 kernel ridge under saturation
    Xa, ya = anchors(w, "multimodal", per, rng, scale=2.0, saturate=True)
    yt = rng.integers(0, K, size=1200)
    Xt = w.express("multimodal", yt, rng.integers(0, N_ID, size=1200),
                   rng=rng, scale=2.0, saturate=True)
    Wlin = ridge(Xa, w.P[ya])
    lin_acc = float((decode(w.P, apply_ridge(Wlin, Xt))[0] == yt).mean())
    gamma = 1.0 / (Xa.shape[1] * Xa.var() + 1e-9)
    def rbf(A, B):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-gamma * d2)
    alpha = np.linalg.solve(rbf(Xa, Xa) + 1.0 * np.eye(len(Xa)), w.P[ya])
    ker_acc = float((decode(w.P, rbf(Xt, Xa) @ alpha)[0] == yt).mean())
    m["kernel_minus_linear_sat"] = ker_acc - lin_acc

    # U10/U11 drift size decides frame-first value
    for tag, drift in [("large", 1.2), ("small", 0.3)]:
        base = form_acc(w, "multimodal", per, rng,
                        test_kw={"drift": drift})[0]
        recal = form_acc(w, "multimodal", max(3, per // 2), rng,
                         train_kw={"drift": drift},
                         test_kw={"drift": drift})[0]
        m[f"drift_{tag}_gain"] = recal - base

    # U12 temporal averaging, slow form
    W_pl = train_dec(w, "plant_like", per, rng)
    yt = rng.integers(0, K, size=1000)
    reps = np.stack([w.express("plant_like", yt,
                     rng.integers(0, N_ID, size=1000), rng=rng)
                     for _ in range(8)])
    single = float((decode(w.P, apply_ridge(W_pl, reps[0]))[0] == yt).mean())
    avg = float((decode(w.P, apply_ridge(
        W_pl, reps.mean(0)))[0] == yt).mean())
    m["temporal_avg_gain"] = avg - single

    # U13 consent revocation
    n = 1800
    yt = rng.integers(0, K, size=n); ids = rng.integers(0, N_ID, size=n)
    W_mm = train_dec(w, "multimodal", per, rng)
    X = w.express("multimodal", yt, ids, rng=rng)
    Z = apply_ridge(W_mm, X)
    id_tr = rng.integers(0, N_ID, size=n); y_tr = rng.integers(0, K, size=n)
    Xtr = w.express("multimodal", y_tr, id_tr, rng=rng)
    Ztr = apply_ridge(W_mm, Xtr)
    cents = np.stack([Ztr[id_tr == i].mean(0) for i in range(N_ID)])
    d_id = ((Z[:, None, :] - cents[None]) ** 2).sum(-1)
    m["identity_after_revocation"] = float((d_id.argmin(1) == ids).mean())
    pattern_common = float((decode(w.P, Z)[0] == yt).mean())
    pattern_present = form_acc(w, "multimodal", per, rng)[0]
    m["pattern_drop_revocation"] = pattern_present - pattern_common

    # U14 calibration ECE
    W_an2 = train_dec(w, "animal_like", per, rng)
    def dists(n_):
        yt_ = rng.integers(0, K, size=n_)
        X_ = w.express("animal_like", yt_,
                       rng.integers(0, N_ID, size=n_), rng=rng)
        pred_, d_ = decode(w.P, apply_ridge(W_an2, X_))
        return yt_, pred_, d_
    yv, _, dv = dists(1200)
    best_T, best_nll = None, 1e18
    for T in [0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]:
        logits = -dv / T
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits); p /= p.sum(1, keepdims=True)
        nll = -np.log(p[np.arange(len(yv)), yv] + 1e-12).mean()
        if nll < best_nll:
            best_nll, best_T = nll, T
    yt2, pred2, d2 = dists(2000)
    logits = -d2 / best_T; logits -= logits.max(1, keepdims=True)
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    conf = p.max(1); correct = (pred2 == yt2).astype(float)
    ece = 0.0
    for lo in np.linspace(0, 0.9, 10):
        sel = (conf >= lo) & (conf < lo + 0.1)
        if sel.sum() > 0:
            ece += sel.mean() * abs(conf[sel].mean() - correct[sel].mean())
    m["ece"] = float(ece); m["calibration_T"] = float(best_T)

    # U15 abstention PPV, rare class prevalence 0.01
    W_at = train_dec(w, "audio_tactile", per, rng)
    n = 20000
    yt = np.where(rng.random(n) < 0.01, 0,
                  rng.integers(1, K, size=n))
    X = w.express("audio_tactile", yt, rng.integers(0, N_ID, size=n), rng=rng)
    pred, d = decode(w.P, apply_ridge(W_at, X))
    sd = np.sort(d, axis=1); margin = sd[:, 1] - sd[:, 0]
    keep = margin >= np.quantile(margin, 0.30)
    def ppv(sel):
        pos = sel & (pred == 0)
        return float((yt[pos] == 0).mean()) if pos.sum() else 0.0
    m["ppv_all"] = ppv(np.ones(n, bool))
    m["ppv_abstain_gain"] = ppv(keep) - m["ppv_all"]

    # U16 sign-flip detection from anchor fit
    W_plain = train_dec(w, "multimodal", per, rng)
    correct_det = 0; trials = 24
    for _ in range(trials):
        flip = bool(rng.random() < 0.5)
        labels = np.repeat(np.arange(K), 4)
        Xp = w.express("multimodal", labels,
                       rng.integers(0, N_ID, size=len(labels)),
                       rng=rng, flip=flip)
        Zp = apply_ridge(W_plain, Xp)
        mse_plain = ((Zp - w.P[labels]) ** 2).mean()
        P_flip = w.P[labels].copy(); P_flip[:, 0] *= -1
        mse_flip = ((Zp - P_flip) ** 2).mean()
        correct_det += int((mse_flip < mse_plain) == flip)
    m["flip_detection_rate"] = correct_det / trials

    # U17/U18 collective averaging, independent vs correlated noise
    W_co = train_dec(w, "collective", per, rng)
    yt = rng.integers(0, K, size=1000)
    base_reps = np.stack([w.express("collective", yt,
                          rng.integers(0, N_ID, size=1000), rng=rng)
                          for _ in range(8)])
    dim = base_reps.shape[2]
    indep = base_reps + rng.normal(scale=0.30, size=base_reps.shape)
    shared_noise = rng.normal(scale=0.30, size=(1, 1000, dim))
    corr = base_reps + shared_noise
    single_c = float((decode(w.P, apply_ridge(
        W_co, indep[0]))[0] == yt).mean())
    avg_indep = float((decode(w.P, apply_ridge(
        W_co, indep.mean(0)))[0] == yt).mean())
    avg_corr = float((decode(w.P, apply_ridge(
        W_co, corr.mean(0)))[0] == yt).mean())
    m["collective_avg_gain"] = avg_indep - single_c
    m["correlated_penalty"] = (avg_indep - single_c) - (avg_corr - single_c)

    # U19 sequence order
    W_seq = train_dec(w, "multimodal", per, rng)
    def trajectories(per_class, shuffle=False):
        feats, labels = [], []
        for c in range(K):
            steps = [(c + t) % K for t in range(4)]
            for _ in range(per_class):
                order = rng.permutation(4) if shuffle else np.arange(4)
                zs = []
                for t in order:
                    lab = np.array([steps[t]])
                    X_ = w.express("multimodal", lab,
                                   rng.integers(0, N_ID, size=1), rng=rng)
                    zs.append(apply_ridge(W_seq, X_)[0])
                feats.append(np.concatenate(zs)); labels.append(c)
        return np.array(feats), np.array(labels)
    Ftr, ytr = trajectories(40)
    cents = np.stack([Ftr[ytr == c].mean(0) for c in range(K)])
    def traj_acc(shuffle):
        F, y = trajectories(40, shuffle=shuffle)
        d = ((F[:, None, :] - cents[None]) ** 2).sum(-1)
        return float((d.argmin(1) == y).mean())
    m["order_gain"] = traj_acc(False) - traj_acc(True)

    # U20 extra sensors once anchors exist
    acc_norm = form_acc(w, "multimodal", per, rng)[0]
    acc_sens = form_acc(w, "multimodal", per, rng,
                        train_kw={"noise_mult": 0.4},
                        test_kw={"noise_mult": 0.4})[0]
    m["extra_sensor_gain_with_anchors"] = acc_sens - acc_norm

    # reported, not gated: partial consent + asymmetry
    half = K // 2
    labels = np.repeat(np.arange(half), per * 2)
    Xa = w.express("visual_text", labels,
                   rng.integers(0, N_ID, size=len(labels)), rng=rng)
    W_pc = ridge(Xa, w.P[labels])
    yt = rng.integers(0, K, size=2000)
    X = w.express("visual_text", yt, rng.integers(0, N_ID, size=2000), rng=rng)
    pred, _ = decode(w.P, apply_ridge(W_pc, X))
    m["partial_consent_gap"] = float(
        (pred[yt < half] == yt[yt < half]).mean()
        - (pred[yt >= half] == yt[yt >= half]).mean())
    m["source_asymmetry"] = float(
        form_acc(w, "multimodal", per, rng)[0]
        - form_acc(w, "plant_like", per, rng)[0])

    checks = {
        "U01": m["dropout_train_gain"] >= 0.15,
        "U02": m["dropout_train_cost"] <= 0.05,
        "U03": m["relay_minus_shuffled"] >= 0.20,
        "U04": m["one_hop_minus_relay"] >= 0.03,
        "U05": m["heldout3_minus_private"] >= 0.15,
        "U06": m["heldout_anchor_gain"] >= 0.05,
        "U07": m["anchor_concavity"] >= 0.02,
        "U08": m["specialist_minus_fair_monolith"] >= 0.03,
        "U09": m["kernel_minus_linear_sat"] >= 0.03,
        "U10": m["drift_large_gain"] >= 0.15,
        "U11": m["drift_small_gain"] <= 0.08,
        "U12": m["temporal_avg_gain"] >= 0.05,
        "U13": m["identity_after_revocation"] <= 0.30
               and m["pattern_drop_revocation"] <= 0.05,
        "U14": m["ece"] <= 0.10,
        "U15": m["ppv_abstain_gain"] >= 0.05,
        "U16": m["flip_detection_rate"] >= 0.90,
        "U17": m["collective_avg_gain"] >= 0.08,
        "U18": m["correlated_penalty"] >= 0.03,
        "U19": m["order_gain"] >= 0.10,
        "U20": m["extra_sensor_gain_with_anchors"] <= 0.03,
    }
    return {"seed": seed, "repair": repair, "K": K,
            "metrics": {k: round(float(v), 4) for k, v in m.items()},
            "checks": checks, "score": f"{sum(checks.values())}/20"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repair", action="store_true")
    args = ap.parse_args()
    seeds = [41201, 41202] if args.repair else [41101, 41102]
    out = [run_seed(s, repair=args.repair) for s in seeds]
    for r in out:
        print(r["seed"], r["score"],
              "FAIL:", [k for k, v in r["checks"].items() if not v])
        print(json.dumps(r["metrics"], indent=1))
    fn = "results_v2_repair.json" if args.repair else "results_v2.json"
    with open(fn, "w") as f:
        json.dump(out, f, indent=1)
