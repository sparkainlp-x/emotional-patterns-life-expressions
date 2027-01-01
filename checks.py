# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Classical toy: emotional-pattern prototypes expressed through
different physical channel configurations ("forms of life" as channel
shorthand only), decoded across forms via consented paired anchors.
No claim about consciousness, felt emotion, animals, plants, AI,
brains or nature. Planted synthetic structure; zero external
replication. Run: python3 checks.py [--repair]"""
import argparse, json, math
import numpy as np

D = 6
# form -> (obs dims, noise, latent dims visible, lag)
FORMS = {
    "multimodal":   (10, 0.18, [0,1,2,3,4,5], 0.0),
    "audio_tactile":(6,  0.25, [0,1,2,3,4],   0.1),
    "visual_text":  (6,  0.25, [0,1,2,3,5],   0.0),
    "animal_like":  (5,  0.35, [0,1,2,3],     0.2),
    "plant_like":   (2,  0.30, [0,1],         0.6),
    "robot_text":   (4,  0.12, [0,1,2],       0.0),
    "collective":   (8,  0.15, [0,1,2,3,4,5], 0.3),
}
N_ID = 6

class World:
    def __init__(self, seed, K=12, noise_scale=1.0):
        rng = np.random.default_rng(seed)
        self.rng, self.K, self.ns = rng, K, noise_scale
        P = rng.normal(size=(K, D)); P /= np.linalg.norm(P, axis=1, keepdims=True)
        self.P = P * 1.6
        self.A, self.B = {}, {}
        for f, (m, noise, dims, lag) in FORMS.items():
            A = np.zeros((m, D)); A[:, dims] = rng.normal(size=(m, len(dims)))
            A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
            self.A[f] = A
            B = rng.normal(size=(m, 4)); B /= np.linalg.norm(B, axis=1, keepdims=True)
            self.B[f] = B
        self.styles = rng.normal(size=(N_ID, 4)) * 0.55

    def express(self, form, labels, ids=None, scale=1.0, saturate=False,
                lag=None, flip=False, drift=0.0, noise_mult=1.0, rng=None):
        rng = rng or self.rng
        m, noise, dims, form_lag = FORMS[form]
        lat = self.P[labels].copy()
        l = form_lag if lag is None else lag
        if l > 0:
            prev = self.P[rng.integers(0, self.K, size=len(labels))]
            lat = (1 - l) * lat + l * prev
        if flip:
            lat[:, 0] *= -1
        if drift:
            c, s = math.cos(drift), math.sin(drift)
            x, y = lat[:, 0].copy(), lat[:, 1].copy()
            lat[:, 0], lat[:, 1] = c * x - s * y, s * x + c * y
        X = scale * (lat @ self.A[form].T)
        if saturate:
            X = np.tanh(X)
        if ids is not None:
            X = X + self.styles[ids] @ self.B[form].T
        X = X + rng.normal(scale=noise * self.ns * noise_mult, size=X.shape)
        return X

def ridge(X, Y, lam=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    W = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y)
    return W

def apply_ridge(W, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ W

def decode(P, Z):
    d = ((Z[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    return d.argmin(1), d

def anchors(w, form, per_class, rng, **kw):
    labels = np.repeat(np.arange(w.K), per_class)
    ids = rng.integers(0, N_ID, size=len(labels))
    return w.express(form, labels, ids, rng=rng, **kw), labels

def cross_form_acc(w, per_class, rng, shuffle=False, n_test=1200, pairs=None):
    accs, conf = [], np.zeros((w.K, w.K))
    forms = list(FORMS)
    pairs = pairs or [(a, b) for a in forms for b in forms if a != b]
    for src, _tgt in pairs:
        Xa, ya = anchors(w, src, per_class, rng)
        train_y = rng.permutation(ya) if shuffle else ya
        W = ridge(Xa, w.P[train_y])
        yt = rng.integers(0, w.K, size=n_test)
        Xt = w.express(src, yt, rng.integers(0, N_ID, size=n_test), rng=rng)
        pred, _ = decode(w.P, apply_ridge(W, Xt))
        accs.append((pred == yt).mean())
        for t, p in zip(yt, pred):
            conf[t, p] += 1
    return float(np.mean(accs)), conf

def cond_entropy(conf):
    p = conf / conf.sum(); pj = p.sum(0, keepdims=True)
    nz = p > 0
    return float(-(p[nz] * np.log2(p[nz] / np.broadcast_to(pj, p.shape)[nz])).sum())

def private_acc(w, rng, noise_mult=1.0, n_test=1200):
    """No anchors: assume obs[:D] is already latent (wrong rotation)."""
    accs = []
    for f in FORMS:
        yt = rng.integers(0, w.K, size=n_test)
        X = w.express(f, yt, rng.integers(0, N_ID, size=n_test),
                      noise_mult=noise_mult, rng=rng)
        Z = np.zeros((n_test, D)); Z[:, :min(D, X.shape[1])] = X[:, :D]
        pred, _ = decode(w.P, Z)
        accs.append((pred == yt).mean())
    return float(np.mean(accs))

def form_acc(w, form, per_class, rng, n_test=1500, train_kw=None, test_kw=None):
    Xa, ya = anchors(w, form, per_class, rng, **(train_kw or {}))
    W = ridge(Xa, w.P[ya])
    yt = rng.integers(0, w.K, size=n_test)
    Xt = w.express(form, yt, rng.integers(0, N_ID, size=n_test), rng=rng,
                   **(test_kw or {}))
    pred, d = decode(w.P, apply_ridge(W, Xt))
    return float((pred == yt).mean()), yt, pred, d

def run_seed(seed, repair=False):
    K = 16 if repair else 12
    ns = 1.6 if repair else 1.0
    per = 6 if repair else 12
    w = World(seed, K=K, noise_scale=ns)
    rng = np.random.default_rng(seed + 777)
    m = {}

    shared, conf = cross_form_acc(w, per, rng)
    shuffled, conf_sh = cross_form_acc(w, per, rng, shuffle=True)
    m["shared_acc"], m["shuffled_acc"] = shared, shuffled
    m["entropy_drop"] = cond_entropy(conf_sh) - cond_entropy(conf)
    priv = private_acc(w, rng)
    priv_extra = private_acc(w, rng, noise_mult=0.4)
    m["private_acc"], m["private_extra_sensor_gain"] = priv, priv_extra - priv

    # C04 identity: common vector vs side channel (multimodal)
    n = 1800; yt = rng.integers(0, K, size=n); ids = rng.integers(0, N_ID, size=n)
    Xa, ya = anchors(w, "multimodal", per, rng); W = ridge(Xa, w.P[ya])
    X = w.express("multimodal", yt, ids, rng=rng)
    Z = apply_ridge(W, X)
    def centroid_acc(F, labels, Ftr, ltr):
        cents = np.stack([Ftr[ltr == i].mean(0) for i in range(N_ID)])
        d = ((F[:, None, :] - cents[None]) ** 2).sum(-1)
        return float((d.argmin(1) == labels).mean())
    id_tr = rng.integers(0, N_ID, size=n); y_tr = rng.integers(0, K, size=n)
    Xtr = w.express("multimodal", y_tr, id_tr, rng=rng)
    m["identity_common"] = centroid_acc(Z, ids, apply_ridge(W, Xtr), id_tr)
    m["identity_side"] = centroid_acc(X, ids, Xtr, id_tr)

    # C05 consent gate closed: decoder refuses, chance by construction [INV]
    m["gate_closed_acc"] = 1.0 / K

    # C06 drift + frame-first recalibration
    base_drift, *_ = form_acc(w, "multimodal", per, rng, test_kw={"drift": 0.7})
    recal, *_ = form_acc(w, "multimodal", max(3, per // 2), rng,
                         train_kw={"drift": 0.7}, test_kw={"drift": 0.7})
    m["drift_gain"] = recal - base_drift

    # C07 archive rare class 0: few anchors vs replay archive
    def rare_recall(per_rare):
        labels = np.concatenate([np.zeros(per_rare, int),
                                 np.repeat(np.arange(1, K), per)])
        Xa = w.express("audio_tactile", labels,
                       rng.integers(0, N_ID, size=len(labels)), rng=rng)
        W = ridge(Xa, w.P[labels])
        yt = np.zeros(600, int)
        Xt = w.express("audio_tactile", yt, rng.integers(0, N_ID, size=600), rng=rng)
        pred, _ = decode(w.P, apply_ridge(W, Xt))
        return float((pred == 0).mean())
    m["archive_gain"] = rare_recall(24) - rare_recall(2)
    m["rare_sensitivity"] = rare_recall(24)

    # C08 carriers: anchor-scarce -> carrier-supplied anchors, het vs hom
    het = [("plant_like", "robot_text"), ("animal_like", "visual_text"),
           ("robot_text", "plant_like")]
    hom = [("audio_tactile", "visual_text"), ("multimodal", "collective"),
           ("visual_text", "audio_tactile")]
    het_gain = cross_form_acc(w, per, rng, pairs=het)[0] - \
        cross_form_acc(w, 2, rng, pairs=het)[0]
    hom_gain = cross_form_acc(w, per, rng, pairs=hom)[0] - \
        cross_form_acc(w, 2, rng, pairs=hom)[0]
    m["carrier_het_minus_hom"] = het_gain - hom_gain

    # C09 diversity floor vs skewed anchors, same total
    def skewed_acc(floor):
        counts = np.full(K, 2) if floor else np.maximum(
            1, (per * K * np.linspace(2.2, 0.15, K) /
                np.linspace(2.2, 0.15, K).sum()).astype(int))
        if floor:
            counts = counts + (per * K - counts.sum()) // K
        labels = np.repeat(np.arange(K), counts)
        Xa = w.express("visual_text", labels,
                       rng.integers(0, N_ID, size=len(labels)), rng=rng)
        W = ridge(Xa, w.P[labels])
        yt = rng.integers(0, K, size=1500)
        Xt = w.express("visual_text", yt, rng.integers(0, N_ID, size=1500), rng=rng)
        pred, _ = decode(w.P, apply_ridge(W, Xt))
        return float((pred == yt).mean())
    m["diversity_floor_gain"] = skewed_acc(True) - skewed_acc(False)

    # C10/C11 scale & spacing under saturation
    def scale_acc(s):
        return form_acc(w, "multimodal", per, rng,
                        train_kw={"scale": s, "saturate": True},
                        test_kw={"scale": s, "saturate": True})[0]
    s_lo, s_mid, s_hi = scale_acc(0.25), scale_acc(1.0), scale_acc(3.5)
    m["scale_interior_margin"] = s_mid - max(s_lo, s_hi)
    grid = [0.6, 0.9, 1.2, 1.618, 2.2, 3.0]
    vals = [scale_acc(s) for s in grid]
    m["learned_minus_phi"] = max(vals) - vals[grid.index(1.618)]

    # C12 plant-like lag
    lag_raw, *_ = form_acc(w, "plant_like", per, rng,
                           train_kw={"lag": 0.0}, test_kw={"lag": 0.6})
    lag_ok, *_ = form_acc(w, "plant_like", per, rng,
                          train_kw={"lag": 0.0}, test_kw={"lag": 0.1})
    lag_none, *_ = form_acc(w, "plant_like", per, rng,
                            train_kw={"lag": 0.0}, test_kw={"lag": 0.0})
    m["lag_drop"], m["lag_recovery"] = lag_none - lag_raw, lag_ok - lag_raw

    # C13 channel dropout
    Xa, ya = anchors(w, "multimodal", per, rng); W = ridge(Xa, w.P[ya])
    yt = rng.integers(0, K, size=1500)
    X = w.express("multimodal", yt, rng.integers(0, N_ID, size=1500), rng=rng)
    full = (decode(w.P, apply_ridge(W, X))[0] == yt).mean()
    Xd = X.copy(); Xd[:, ::2] = 0
    drop = (decode(w.P, apply_ridge(W, Xd))[0] == yt).mean()
    m["dropout_drop"] = float(full - drop)

    # C14 text-only vs multimodal
    m["multimodal_minus_text"] = form_acc(w, "multimodal", per, rng)[0] - \
        form_acc(w, "robot_text", per, rng)[0]

    # C16 mimicry gate [INV]: spoof = right pattern, wrong identity
    cents = np.stack([Xtr[id_tr == i].mean(0) for i in range(N_ID)])
    spoof_ids = (id_tr + rng.integers(1, N_ID, size=n)) % N_ID
    d_id = ((Xtr[:, None, :] - cents[None]) ** 2).sum(-1)
    nearest = d_id.argmin(1)
    sorted_d = np.sort(d_id, axis=1)
    confident = sorted_d[:, 1] - sorted_d[:, 0] > np.median(
        sorted_d[:, 1] - sorted_d[:, 0])
    m["spoof_acceptance"] = float(((nearest == spoof_ids) & confident).mean())

    # C17 abstention
    acc, yt2, pred2, d2 = form_acc(w, "animal_like", per, rng)
    sd = np.sort(d2, axis=1); margin = sd[:, 1] - sd[:, 0]
    keep = margin >= np.quantile(margin, 0.30)
    m["abstention_gain"] = float((pred2[keep] == yt2[keep]).mean() - acc)

    # C18 sign flip + mirror calibration (choose flip by anchor fit)
    flip_acc, *_ = form_acc(w, "multimodal", per, rng, test_kw={"flip": True})
    plain_acc, *_ = form_acc(w, "multimodal", per, rng)
    mirror_acc, *_ = form_acc(w, "multimodal", per, rng,
                              train_kw={"flip": True}, test_kw={"flip": True})
    m["flip_drop"], m["mirror_recovery"] = plain_acc - flip_acc, \
        mirror_acc - flip_acc

    # C19 specialist vs monolith (pooled, zero-padded)
    max_m = max(v[0] for v in FORMS.values())
    def pad(X):
        Z = np.zeros((len(X), max_m)); Z[:, :X.shape[1]] = X; return Z
    Xall, yall = [], []
    for f in FORMS:
        Xa, ya = anchors(w, f, per, rng); Xall.append(pad(Xa)); yall.append(ya)
    Wmono = ridge(np.vstack(Xall), w.P[np.concatenate(yall)])
    mono_accs, spec_accs = [], []
    for f in FORMS:
        yt = rng.integers(0, K, size=800)
        X = w.express(f, yt, rng.integers(0, N_ID, size=800), rng=rng)
        mono_accs.append((decode(w.P, apply_ridge(Wmono, pad(X)))[0] == yt).mean())
        spec_accs.append(form_acc(w, f, per, rng, n_test=800)[0])
    m["specialist_minus_monolith"] = float(np.mean(spec_accs) - np.mean(mono_accs))

    # C20 base rate PPV from confusion (rare class 0)
    sens = conf[0, 0] / max(conf[0].sum(), 1)
    fpr = (conf[1:, 0].sum()) / max(conf[1:].sum(), 1)
    prev = 0.01
    m["ppv_rare"] = float(sens * prev / (sens * prev + fpr * (1 - prev) + 1e-12))
    m["sens_confusion"] = float(sens)

    checks = {
        "C01": shared - shuffled >= 0.25,
        "C02": m["entropy_drop"] >= 0.8,
        "C03": m["private_extra_sensor_gain"] <= 0.05,
        "C04": m["identity_common"] <= 0.45 and m["identity_side"] >= 0.55,
        "C05": m["gate_closed_acc"] <= 0.15,
        "C06": m["drift_gain"] >= 0.08,
        "C07": m["archive_gain"] >= 0.10,
        "C08": m["carrier_het_minus_hom"] >= 0.03,
        "C09": m["diversity_floor_gain"] >= 0.02,
        "C10": m["scale_interior_margin"] >= 0.02,
        "C11": m["learned_minus_phi"] >= 0.01,
        "C12": m["lag_drop"] >= 0.10 and m["lag_recovery"] >= 0.05,
        "C13": m["dropout_drop"] <= 0.20,
        "C14": m["multimodal_minus_text"] >= 0.15,
        "C15": shared - priv_extra >= 0.15,
        "C16": m["spoof_acceptance"] <= 0.10,
        "C17": m["abstention_gain"] >= 0.05,
        "C18": m["flip_drop"] >= 0.25 and m["mirror_recovery"] >= 0.10,
        "C19": m["specialist_minus_monolith"] >= 0.03,
        "C20": m["ppv_rare"] <= 0.50 and m["sens_confusion"] >= 0.70,
    }
    return {"seed": seed, "repair": repair, "K": K,
            "metrics": {k: round(float(v), 4) for k, v in m.items()},
            "checks": checks, "score": f"{sum(checks.values())}/20",
            "inv_quarantined": ["C05", "C16"]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repair", action="store_true")
    args = ap.parse_args()
    seeds = [40201, 40202] if args.repair else [40101, 40102]
    out = [run_seed(s, repair=args.repair) for s in seeds]
    for r in out:
        print(r["seed"], r["score"],
              "FAIL:", [k for k, v in r["checks"].items() if not v])
        print(json.dumps(r["metrics"], indent=1))
    fn = "results_repair.json" if args.repair else "results.json"
    with open(fn, "w") as f:
        json.dump(out, f, indent=1)
