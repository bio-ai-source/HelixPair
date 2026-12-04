"""Bound the independent count contrast on a fully enumerated finite panel."""
import math

import numpy as np
from scipy.special import rel_entr
from scipy.stats import beta

from .finite_bounds import kl_box, log_upper, unrestricted_interval


def array(value, name, shape, *, positive=False):
    arr = np.asarray(value, dtype=float)
    if (arr.shape != shape or not np.isfinite(arr).all() or (arr < 0).any()
            or (positive and np.any(arr == 0))):
        raise ValueError(f"{name} requires finite {'positive' if positive else 'nonnegative'} entries of shape {shape}")
    return arr


def probability(value, name, shape, *, positive=False):
    arr = array(value, name, shape, positive=positive)
    if not np.isclose(arr.sum(), 1, atol=1e-9, rtol=0):
        raise ValueError(f"{name} must sum to one")
    return arr / arr.sum()


def weights(value, q, name):
    w = array(value, name, q.shape, positive=True)
    total = q @ w
    if not np.isclose(total, 1, atol=1e-9, rtol=0):
        raise ValueError(f"{name} must have input-weighted mean one")
    return w / total


def number(value, name):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def assay(data, side):
    names = data["states"]
    if (not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(names) != len(set(names))):
        raise ValueError(f"{side}.states needs distinct, nonempty state labels")
    size = (len(names),)
    q = probability(data["input"], side + ".input", size, positive=True)
    p = probability(data["selected"], side + ".selected", size)
    centre = weights(data.get("centre", np.ones(size)), q, side + ".centre")
    return q, p, centre


def losses(w, q, p):
    logw = np.log(w)
    kl = float(rel_entr(p, q * w).sum())
    bce = float((p @ np.logaddexp(0, -logw) + q @ np.logaddexp(0, logw)) / 2)
    return np.array([kl, bce])


def confirmation(data):
    counts = [data[k] for k in ("target_count", "background_count")]
    if any(type(x) is not int or x < 0 for x in counts) or not sum(counts):
        raise ValueError("Provide nonnegative integer confirmation counts and at least one read")
    a, b = [number(data[k], k) for k in ("target_exposure", "background_exposure")]
    alpha = number(data.get("alpha", 0.025), "alpha")
    if min(a, b) == 0 or not 0 < alpha < 0.5:
        raise ValueError("Exposures must be positive and alpha must lie between 0 and 0.5")
    k, j = counts
    lo = beta.ppf(alpha, k, j + 1) if k else 0
    return math.log(lo) - math.log1p(-lo) + math.log(b) - math.log(a) if lo else -math.inf


def evaluate(data):
    for key in ("complete_joint_support", "independent_confirmation"):
        if type(data[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    c = confirmation(data)
    result = dict(status=None, lower_count=c if math.isfinite(c) else None,
                  lower_count_is_minus_infinity=c == -math.inf, witness=None, lower_reference=None,
                  upper_reference=None, bound_method=None, references_checked=[])
    if not data["complete_joint_support"]:
        result["status"] = "incomplete_joint_support"
        return result
    left, right = [assay(data[k], k) for k in ("left", "right")]
    shape = (len(left[0]), len(right[0]))
    g = probability(data["target_joint"], "target_joint", shape)
    b = probability(data["background_joint"], "background_joint", shape)
    budgets = np.array([number(data["tau"], "tau"), number(data["zeta"], "zeta")])
    bases = [losses(w, q, p) for q, p, w in (left, right)]
    fits = [("centre", left[2], right[2])]
    if np.all(left[1] > 0) and np.all(right[1] > 0):
        fits.append(("single_factor_MLE", left[1] / left[0], right[1] / right[0]))
    for candidate in data.get("reference_pairs", []):
        name = candidate["name"]
        if not isinstance(name, str) or not name or any(name == prior[0] for prior in fits):
            raise ValueError("Reference names must be distinct nonempty strings")
        fits.append((name, weights(candidate["left"], left[0], name), weights(candidate["right"], right[0], name)))
    best, winner = -math.inf, None
    for name, f, h in fits:
        rises = np.stack([losses(w, q, p) - baseline for w, (q, p, _), baseline
                          in zip((f, h), (left, right), bases)])
        ok = bool(np.all(rises <= budgets))
        ratio = math.log(float(f @ g @ h)) - math.log(float(f @ b @ h))
        result["references_checked"].append(dict(name=name, feasible=ok, log_contrast=ratio,
                                                kl_rise=rises[:, 0].tolist(), bce_rise=rises[:, 1].tolist()))
        if ok and ratio > best:
            best, winner = ratio, name
    outer = float(unrestricted_interval(g, b)[1])
    method = "cell_ratio"
    # Two valid outer bounds. The KL box relaxes the BCE constraint.
    if min(shape) <= 10:
        boxes = [kl_box(q, p, w, budgets[0]) for q, p, w in (left, right)]
        bounded = log_upper(g, b, *boxes)
        if bounded <= outer:
            outer, method = bounded, "KL_box"
    result.update(lower_reference=best, upper_reference=outer if math.isfinite(outer) else None,
                  bound_method=method if math.isfinite(outer) else "unbounded")
    if not data["independent_confirmation"]:
        status = "exploratory_counts"
    elif c <= 0:
        status = "below_count_support"
    elif best >= c:
        status = "feasible_witness"
        result["witness"] = winner
    elif c > outer + 1e-10:
        status = "independent_excluded"
    else:
        status = "unresolved"
    result["status"] = status
    return result
