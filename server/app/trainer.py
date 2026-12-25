from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, StratifiedKFold

from .features import (
    BAND_LABELS,
    FEATURE_DIM,
    NUM_SPEC_BANDS,
    extract_event_features_partial,
    extract_post_frames_from_wav_bytes,
)

JST = timezone(timedelta(hours=9))
MAX_TREES = 30
MAX_DEPTH = 5
MAX_NODES_PER_TREE = 64
PROTOTYPE_DIM = 64


def evaluate_model_json(
    model_dict: dict[str, Any],
    features: list[float] | np.ndarray,
    num_frames: int = 32,
    early_chime_hint: str | None = None,
) -> dict[str, Any]:
    """Python verifier matching C++ evaluateMlModel() bit-for-bit."""
    f = np.asarray(features, dtype=np.float64)
    classes: list[str] = model_dict["classes"]
    num_classes = len(classes)
    if num_classes < 2:
        return {"accepted": False, "predicted_class": "Noise", "confidence": 0.0, "prototype_sim": 0.0}

    valid_blocks = 4 if num_frames >= 28 else (3 if num_frames >= 20 else (2 if num_frames >= 12 else 1))
    valid_dims = valid_blocks * NUM_SPEC_BANDS

    norm = float(np.sqrt(np.sum(f[:valid_dims] ** 2))) + 1e-8
    f_norm = f[:valid_dims] / norm

    sim = np.zeros(num_classes, dtype=np.float64)
    for c in range(1, num_classes):
        proto = np.asarray(model_dict["prototypes"][c][:valid_dims], dtype=np.float64)
        p_norm = float(np.sqrt(np.sum(proto ** 2))) + 1e-8
        sim[c] = max(0.0, float(np.dot(f_norm, proto / p_norm)))

    trees = model_dict.get("trees", [])
    tree_prob = np.zeros(num_classes, dtype=np.float64)
    alpha = float(model_dict.get("alpha", 0.6))
    if len(trees) > 0:
        for tree in trees:
            node = 0
            feat = tree["feat"]
            thresh = tree["thresh"]
            left = tree["left"]
            right = tree["right"]
            probs = tree["probs"]
            for _ in range(32):
                f_idx = feat[node]
                if f_idx < 0:
                    break
                next_node = left[node] if f[f_idx] <= thresh[node] else right[node]
                if next_node < 0 or next_node >= len(feat):
                    break
                node = next_node
            tree_prob += np.asarray(probs[node], dtype=np.float64)
        tree_prob /= float(len(trees))
    else:
        alpha = 0.0

    if num_frames < 20 and early_chime_hint == "Entrance":
        if "Entrance" in classes and "Genkan" in classes:
            idx_ent = classes.index("Entrance")
            idx_gen = classes.index("Genkan")
            tree_prob[idx_ent] = min(1.0, tree_prob[idx_ent] + tree_prob[idx_gen])

    scores = np.zeros(num_classes, dtype=np.float64)
    for c in range(1, num_classes):
        scores[c] = alpha * tree_prob[c] + (1.0 - alpha) * sim[c]

    best_c = int(np.argmax(scores[1:]) + 1)
    thresh_c = float(model_dict["class_thresholds"][best_c])
    min_sim_c = float(model_dict["class_min_sim"][best_c])

    if scores[best_c] >= thresh_c and sim[best_c] >= min_sim_c:
        return {
            "accepted": True,
            "predicted_class": classes[best_c],
            "confidence": float(scores[best_c]),
            "prototype_sim": float(sim[best_c]),
        }
    return {
        "accepted": False,
        "predicted_class": "Noise",
        "confidence": float(1.0 - scores[best_c]),
        "prototype_sim": float(sim[best_c]),
    }


def _export_tree(sk_tree, class_mapping: list[int], total_classes: int) -> dict[str, Any]:
    t = sk_tree.tree_
    node_count = min(int(t.node_count), MAX_NODES_PER_TREE)
    feat_list: list[int] = []
    thresh_list: list[float] = []
    left_list: list[int] = []
    right_list: list[int] = []
    probs_list: list[list[float]] = []

    for i in range(node_count):
        is_leaf = t.children_left[i] == t.children_right[i]
        if is_leaf:
            feat_list.append(-1)
            thresh_list.append(0.0)
            left_list.append(-1)
            right_list.append(-1)
            counts = t.value[i][0]
            total = float(np.sum(counts)) + 1e-9
            p = [0.0] * total_classes
            for sk_idx, target_c in enumerate(class_mapping):
                p[target_c] = round(float(counts[sk_idx] / total), 4)
            probs_list.append(p)
        else:
            feat_list.append(int(t.feature[i]))
            thresh_list.append(round(float(t.threshold[i]), 5))
            left_list.append(int(t.children_left[i]))
            right_list.append(int(t.children_right[i]))
            probs_list.append([])

    return {
        "feat": feat_list,
        "thresh": thresh_list,
        "left": left_list,
        "right": right_list,
        "probs": probs_list,
    }


def _generate_synthetic_negatives(n: int = 12, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    negs = np.zeros((n, FEATURE_DIM), dtype=np.float64)
    for i in range(n):
        if i % 3 == 0:
            spec = rng.uniform(0.35, 0.95, size=(4, NUM_SPEC_BANDS))
            spec[:, :4] *= rng.uniform(1.0, 1.5)
            spec = spec / (np.max(spec) + 1e-6)
            negs[i, :64] = spec.reshape(64)
            negs[i, 64:80] = rng.uniform(0.20, 0.55, size=16)
            negs[i, 80] = rng.uniform(0.60, 0.90)
            negs[i, 81] = rng.uniform(0.06, 0.16)
            negs[i, 82] = rng.uniform(0.8, 3.0)
            negs[i, 83] = rng.uniform(0.3, 1.8)
            negs[i, 84] = rng.uniform(0.25, 0.95)
        elif i % 3 == 1:
            spec = np.zeros((4, NUM_SPEC_BANDS), dtype=np.float64)
            spec[0, :] = rng.uniform(0.4, 1.0, size=NUM_SPEC_BANDS)
            spec[1:, :] = rng.uniform(0.0, 0.08, size=(3, NUM_SPEC_BANDS))
            negs[i, :64] = spec.reshape(64)
            negs[i, 64:80] = rng.uniform(0.30, 0.80, size=16)
            negs[i, 80] = rng.uniform(0.70, 0.92)
            negs[i, 81] = rng.uniform(0.08, 0.18)
            negs[i, 82] = rng.uniform(0.5, 2.5)
            negs[i, 83] = rng.uniform(0.4, 2.0)
            negs[i, 84] = rng.uniform(0.03, 0.12)
        else:
            spec = np.zeros((4, NUM_SPEC_BANDS), dtype=np.float64)
            spec[:, 0:3] = rng.uniform(0.5, 1.0, size=(4, 3))
            spec[:, 3:] = rng.uniform(0.05, 0.25, size=(4, 13))
            negs[i, :64] = spec.reshape(64)
            negs[i, 64:80] = rng.uniform(0.05, 0.25, size=16)
            negs[i, 80] = rng.uniform(0.65, 0.88)
            negs[i, 81] = rng.uniform(0.10, 0.24)
            negs[i, 82] = rng.uniform(1.2, 4.0)
            negs[i, 83] = rng.uniform(0.1, 0.5)
            negs[i, 84] = rng.uniform(0.4, 1.0)
    return negs


def _compute_prototypes(X: np.ndarray, y: np.ndarray, num_classes: int) -> np.ndarray:
    protos = np.zeros((num_classes, PROTOTYPE_DIM), dtype=np.float64)
    for c in range(1, num_classes):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        sub = X[idx, :PROTOTYPE_DIM]
        norms = np.linalg.norm(sub, axis=1, keepdims=True) + 1e-8
        mean_vec = np.mean(sub / norms, axis=0)
        m_norm = float(np.linalg.norm(mean_vec)) + 1e-8
        protos[c] = mean_vec / m_norm
    return protos


def _compute_trigger_mask(X_real: np.ndarray, y_real: np.ndarray, classes: list[str]) -> int:
    mask = (1 << 5) if ("Genkan" in classes or "Entrance" in classes) else 0
    for c in range(1, len(classes)):
        if classes[c] in ("Genkan", "Entrance"):
            continue
        for x in X_real[y_real == c]:
            b0 = x[0:16]
            b0_max = float(np.max(b0))
            if b0_max <= 0.0:
                continue
            for b in range(NUM_SPEC_BANDS):
                if b0[b] >= 0.70 * b0_max:
                    mask |= 1 << b
    if mask == 0:
        mask = 1 << 5
    return int(mask & 0xFFFF)


def _fit_bundle(
    X_real: np.ndarray,
    y_real: np.ndarray,
    classes: list[str],
    horizon_samples: list[tuple[np.ndarray, int, int, str | None]] | None = None,
    version: int = 1,
    random_state: int = 42,
) -> dict[str, Any]:
    num_classes = len(classes)
    real_noise_count = int(np.sum(y_real == 0))

    if horizon_samples is None:
        horizon_samples = [(X_real[i], int(y_real[i]), 32, None) for i in range(len(X_real))]

    X_rf = np.array([h[0] for h in horizon_samples], dtype=np.float64)
    y_rf = np.array([h[1] for h in horizon_samples], dtype=int)

    if real_noise_count < 4:
        synth = _generate_synthetic_negatives(12, seed=random_state)
        X_train = np.vstack([X_rf, synth])
        y_train = np.concatenate([y_rf, np.zeros(len(synth), dtype=int)])
    else:
        X_train = X_rf
        y_train = y_rf

    pos_counts = {c: int(np.sum(y_real == c)) for c in range(1, num_classes)}
    min_pos_count = min(pos_counts.values()) if pos_counts else 0

    if len(X_real) >= 6 and real_noise_count >= 2 and min_pos_count >= 2:
        alpha = 0.65
    elif min_pos_count >= 1 and len(X_train) >= 6:
        alpha = 0.50
    else:
        alpha = 0.30

    protos = _compute_prototypes(X_real, y_real, num_classes)

    clf = RandomForestClassifier(
        n_estimators=MAX_TREES,
        max_depth=MAX_DEPTH,
        min_samples_leaf=1,
        max_leaf_nodes=MAX_NODES_PER_TREE // 2,
        class_weight="balanced",
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    sk_classes = [int(c) for c in clf.classes_]
    trees = [_export_tree(est, sk_classes, num_classes) for est in clf.estimators_]

    model_dict: dict[str, Any] = {
        "version": version,
        "trained_at": datetime.now(JST).isoformat(timespec="seconds"),
        "classes": classes,
        "class_thresholds": [0.0] + [0.45] * (num_classes - 1),
        "class_min_sim": [0.0] + [0.55] * (num_classes - 1),
        "alpha": round(float(alpha), 3),
        "trigger_band_mask": _compute_trigger_mask(X_real, y_real, classes),
        "prototypes": [[round(float(v), 5) for v in row] for row in protos],
        "trees": trees,
    }

    # Precompute probabilities & partial similarities across all training horizons + synthetic negatives
    eval_items: list[tuple[np.ndarray, int, int, str | None]] = list(horizon_samples)
    if real_noise_count < 4:
        for row in synth:
            eval_items.append((row, 0, 32, None))

    X_eval = np.array([e[0] for e in eval_items], dtype=np.float64)
    probs_raw = clf.predict_proba(X_eval)
    probs_full = np.zeros((len(eval_items), num_classes), dtype=np.float64)
    for sk_i, tc in enumerate(sk_classes):
        probs_full[:, tc] = probs_raw[:, sk_i]

    idx_ent = classes.index("Entrance") if "Entrance" in classes else -1
    idx_gen = classes.index("Genkan") if "Genkan" in classes else -1

    def _item_sim_and_score(idx: int, c: int) -> tuple[float, float]:
        feat_vec, _, n_frames, hint = eval_items[idx]
        valid_blocks = 4 if n_frames >= 28 else (3 if n_frames >= 20 else (2 if n_frames >= 12 else 1))
        valid_dims = valid_blocks * NUM_SPEC_BANDS
        f_sub = feat_vec[:valid_dims]
        p_sub = protos[c][:valid_dims]
        f_n = float(np.linalg.norm(f_sub)) + 1e-8
        p_n = float(np.linalg.norm(p_sub)) + 1e-8
        sim_val = max(0.0, float(np.dot(f_sub / f_n, p_sub / p_n)))

        tp = float(probs_full[idx, c])
        if n_frames < 20 and hint == "Entrance" and c == idx_ent and idx_gen >= 1:
            tp = min(1.0, tp + float(probs_full[idx, idx_gen]))
        score_val = alpha * tp + (1.0 - alpha) * sim_val
        return sim_val, score_val

    for c in range(1, num_classes):
        pos_indices = [i for i, it in enumerate(eval_items) if it[1] == c]
        if not pos_indices:
            continue
        neg_indices = [i for i, it in enumerate(eval_items) if it[1] != c]

        pos_pairs = [_item_sim_and_score(i, c) for i in pos_indices]
        min_pos_sim = min(p[0] for p in pos_pairs)
        min_pos_score = min(p[1] for p in pos_pairs)

        if neg_indices:
            neg_scores = [_item_sim_and_score(i, c)[1] for i in neg_indices]
            max_neg_score = max(neg_scores)
        else:
            max_neg_score = 0.3

        if min_pos_score > max_neg_score + 0.04:
            cal_thresh = 0.45 * min_pos_score + 0.55 * max_neg_score
        else:
            cal_thresh = max(0.35, min_pos_score - 0.05)

        cal_min_sim = max(0.45, min(0.82, min_pos_sim - 0.12))
        model_dict["class_thresholds"][c] = round(float(min(cal_thresh, min_pos_score - 0.02)), 3)
        model_dict["class_min_sim"][c] = round(float(cal_min_sim), 3)

    return model_dict


def train_model_from_events(
    labeled_events: list[dict[str, Any]],
    available_classes: list[str],
    audio_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Train multi-class multi-horizon RandomForest + Prototype Cosine Similarity model.
    Returns (model_dict, metrics_dict).
    """
    if not labeled_events:
        raise ValueError("学習に使えるラベル済みイベントが0件です。先に正解・誤検知を振り分けてください。")

    present_positives = [
        c for c in available_classes
        if c != "Noise" and any(ev["label"] == c for ev in labeled_events)
    ]
    if not present_positives:
        raise ValueError("正例クラス（玄関・エントランス・電話など）のラベル済みデータが1件以上必要です。")

    classes = ["Noise"] + present_positives
    class_to_idx = {name: i for i, name in enumerate(classes)}

    filtered = [ev for ev in labeled_events if ev["label"] in class_to_idx]
    X_real = np.array([ev["features"] for ev in filtered], dtype=np.float64)
    y_real = np.array([class_to_idx[ev["label"]] for ev in filtered], dtype=int)

    # Build multi-horizon samples so early detection (~0.94s-1.35s) matches 2.05s accuracy
    horizon_samples: list[tuple[np.ndarray, int, int, str | None]] = []
    for i, ev in enumerate(filtered):
        lbl = ev["label"]
        c_idx = class_to_idx[lbl]
        horizon_samples.append((X_real[i], c_idx, 32, None))

        wav_name = ev.get("audio_filename", "")
        if audio_dir and wav_name:
            wav_path = audio_dir / wav_name
            if wav_path.exists():
                try:
                    frames_32 = extract_post_frames_from_wav_bytes(wav_path.read_bytes())
                    f22 = np.array(extract_event_features_partial(frames_32, 22), dtype=np.float64)
                    horizon_samples.append((f22, c_idx, 22, "Genkan" if lbl == "Genkan" else None))
                    if lbl != "Genkan":
                        f16 = np.array(extract_event_features_partial(frames_32, 16), dtype=np.float64)
                        horizon_samples.append((f16, c_idx, 16, "Entrance" if lbl == "Entrance" else None))
                except Exception:
                    pass

    model_dict = _fit_bundle(X_real, y_real, classes, horizon_samples=horizon_samples, version=1)

    preds_train = [evaluate_model_json(model_dict, row)["predicted_class"] for row in X_real]
    y_true_names = [classes[idx] for idx in y_real]
    train_acc = sum(1 for p, t in zip(preds_train, y_true_names) if p == t) / len(y_true_names)

    positive_indices = [i for i, idx in enumerate(y_real) if idx > 0]
    noise_indices = [i for i, idx in enumerate(y_real) if idx == 0]
    pos_recall = (
        sum(1 for i in positive_indices if preds_train[i] == y_true_names[i]) / len(positive_indices)
        if positive_indices
        else 1.0
    )
    noise_rejection = (
        sum(1 for i in noise_indices if preds_train[i] == "Noise") / len(noise_indices)
        if noise_indices
        else 1.0
    )

    cv_acc = None
    min_class_count = min(int(np.sum(y_real == idx)) for idx in range(len(classes)) if np.sum(y_real == idx) > 0)
    if len(X_real) >= 8 and min_class_count >= 2:
        try:
            splitter = LeaveOneOut() if len(X_real) <= 30 else StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)
            cv_correct = 0
            cv_total = 0
            for tr_idx, te_idx in splitter.split(X_real, y_real):
                if len(np.unique(y_real[tr_idx])) < len(np.unique(y_real)):
                    continue
                fold_model = _fit_bundle(X_real[tr_idx], y_real[tr_idx], classes, version=1)
                for ti in te_idx:
                    pred = evaluate_model_json(fold_model, X_real[ti])["predicted_class"]
                    if pred == classes[y_real[ti]]:
                        cv_correct += 1
                    cv_total += 1
            if cv_total > 0:
                cv_acc = round(cv_correct / cv_total, 4)
        except Exception:
            cv_acc = None

    class_counts = {name: int(np.sum(y_real == i)) for i, name in enumerate(classes)}
    active_bands = [BAND_LABELS[b] for b in range(NUM_SPEC_BANDS) if model_dict["trigger_band_mask"] & (1 << b)]

    metrics = {
        "total_labeled": len(filtered),
        "class_counts": class_counts,
        "train_accuracy": round(float(train_acc), 4),
        "positive_recall": round(float(pos_recall), 4),
        "noise_rejection_rate": round(float(noise_rejection), 4),
        "cv_accuracy": cv_acc,
        "alpha": model_dict["alpha"],
        "num_trees": len(model_dict["trees"]),
        "trigger_band_mask": model_dict["trigger_band_mask"],
        "active_trigger_bands": active_bands,
        "class_thresholds": {classes[c]: model_dict["class_thresholds"][c] for c in range(len(classes))},
        "class_min_sim": {classes[c]: model_dict["class_min_sim"][c] for c in range(len(classes))},
    }

    return model_dict, metrics
