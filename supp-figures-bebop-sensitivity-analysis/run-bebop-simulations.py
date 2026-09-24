import itertools
import json

from collections import deque
from pathlib import Path
from typing import TypedDict, NotRequired

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib.gridspec import GridSpec
from scipy.special import xlogy
from scipy.stats import combine_pvalues



sns.set_theme(context='paper',
              style='ticks',
              palette='deep',
              font='sans-serif',
              font_scale=1.25,
              color_codes=True,
              rc={
                  "axes.spines.right": False,
                  "axes.spines.top": False,
                  "figure.constrained_layout.use": True,
                  "figure.dpi": 100,
                  "font.sans-serif": ["Helvetica"],
                  "legend.frameon": True,
                  "legend.fancybox": True,
                #   "lines.linewidth": 2.0,
                  "savefig.transparent": True,
                  "text.usetex": True
                 }
             )



class Params(TypedDict):
    name: str
    end_time: float
    nbinom_R0: NotRequired[float]
    nbinom_k: NotRequired[float]
    # nbinom_min: int
    # nbinom_max: int
    gamma_alpha: float
    gamma_sigma: float
    eta: NotRequired[float]
    sigmoid_slope: float
    sigmoid_center: float
    sigmoid_asymmetry: float
    min_outbreak_size: int
    max_outbreak_size: int
    max_nb_attempts: int
    nb_bins: int
    time_bin_centers: NotRequired[list[float]]
    time_bin_edges: NotRequired[list[float]]
    secinf_bin_centers: NotRequired[list[float]]
    secinf_bin_edges: NotRequired[list[float]]
    meta_cols: NotRequired[list[str]]
    dist_cols: NotRequired[list[str]]
    stat_cols: NotRequired[list[str]]



def complete_and_save_params(params: Params) -> None:
    time_bin_edges = np.linspace(0, params["end_time"], params["nb_bins"] + 1)
    params["time_bin_edges"] = time_bin_edges.tolist()
    params["time_bin_centers"] = (0.5 * (time_bin_edges[:-1] + time_bin_edges[1:])).tolist()

    # secinf_bin_edges = np.arange(params["nbinom_min"]-0.5, params["nbinom_max"] + 1.5, 1)
    # params["secinf_bin_edges"] = secinf_bin_edges.tolist()
    # params["secinf_bin_centers"] = (0.5 * (secinf_bin_edges[:-1] + secinf_bin_edges[1:])).tolist()

    params["meta_cols"] = ["sim_id", "R0", "k", "eta", "t1", "t2", "dist_type"]
    params["dist_cols"] = [f"p_{k}" for k in range(1, params["nb_bins"] + 1)]
    params["stat_cols"] = ["sim_id", "R0", "k", "eta",
                        #    "w_obs",  "w_pval",  "w_null_avg",  "w_null_025",  "w_null_160",  "w_null_500",  "w_null_840",  "w_null_975",
                           "js_obs", "js_pval", "js_null_avg", "js_null_025", "js_null_160", "js_null_500", "js_null_840", "js_null_975"]

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / f"{params['name']}.json", "w") as f:
        json.dump(params, f, indent=2)

    # fig_dir = data_dir / "figures"
    # fig_dir.mkdir(parents=True, exist_ok=True)



# def to_prob(hist, axis=-1):
#     """Normalize count array(s) to probability vector(s) along `axis`."""
#     hist = np.asarray(hist, dtype=float)
#     total = hist.sum(axis=axis, keepdims=True)
#     if np.any(total == 0):
#         raise ValueError("to_prob: histogram with zero total count")
#     return hist / total



def to_mass(hist, axis=-1):
    """Probability mass per bin (sums to 1) — use for JSD, KS tests, Wasserstein, etc."""
    hist = np.asarray(hist, dtype=float)
    total = hist.sum(axis=axis, keepdims=True)
    if np.any(total == 0):
        raise ValueError("to_mass: histogram with zero total count")
    return hist / total



def count_integers(a, atol=1e-9, rtol=1e-9):
    """Number of integers in each half-open bin [a[i], a[i+1]),
    with the final bin closed on the right.

    Assumes `a` is strictly monotone increasing.
    """
    a = np.asarray(a, dtype=float)

    # Snap edges that are within tolerance of an integer to that integer,
    # so that float noise (e.g. from log-spaced edges) doesn't shift an
    # edge across a ceil()/equality boundary by one ULP.
    rounded = np.round(a)
    a = np.where(np.isclose(a, rounded, atol=atol, rtol=rtol), rounded, a)

    lo = a[:-1]
    hi = a[1:]

    counts = (np.ceil(hi) - np.ceil(lo)).astype(int)

    # Close the last bin on the right.
    if a[-1] == np.floor(a[-1]):
        counts[-1] += 1

    return counts



def to_density(hist, edges, axis=-1):
    """Probability density per integer bin (integrates to 1 against integer widths)."""
    mass = to_mass(hist, axis=axis)
    widths = count_integers(edges)

    idx = axis % mass.ndim
    shape = [1] * mass.ndim
    shape[idx] = widths.size
    widths = widths.reshape(shape)

    density = np.zeros_like(mass, dtype=float)
    np.divide(mass, widths, out=density, where=widths != 0)

    return density



# def to_density(hist, edges, axis=-1):
#     """Probability density per bin (integrates to 1 against bin widths) — use for plotting."""
#     mass = to_mass(hist, axis=axis)
#     widths = np.diff(edges)
#     idx = axis % mass.ndim
#     shape = [1] * mass.ndim
#     shape[idx] = widths.size
#     return mass / widths.reshape(shape)



# def wasserstein_from_hist(hist_p, hist_q, spacing=1.0):
#     """
#     1-Wasserstein (earth mover's) distance between histograms defined on
#     the same ordered, equally-spaced support (e.g. integers 1..100).

#     Vectorized: hist_p, hist_q can be 1D (n_bins,) or 2D (n_draws, n_bins).
#     Equivalent to scipy.stats.wasserstein_distance for this equal-spacing
#     case, but much faster when computing many draws at once.
#     """
#     p = to_prob(hist_p)
#     q = to_prob(hist_q)
#     cdf_p = np.cumsum(p, axis=-1)
#     cdf_q = np.cumsum(q, axis=-1)
#     return np.sum(np.abs(cdf_p - cdf_q), axis=-1) * spacing


def js_divergence(hist_p, hist_q, base=2.0):
    """
    Jensen-Shannon divergence (bounded in [0, 1] for base=2) between
    histograms. Handles zero-count bins natively (xlogy(0, .) = 0), no
    smoothing needed. Vectorized over a leading (n_draws,) axis.

    Take sqrt() of the result if you want the JS *distance* (a proper
    metric) rather than the divergence.
    """
    p = to_mass(hist_p)
    q = to_mass(hist_q)
    m = 0.5 * (p + q)
    kl_pm = np.sum(xlogy(p, p) - xlogy(p, m), axis=-1)
    kl_qm = np.sum(xlogy(q, q) - xlogy(q, m), axis=-1)
    jsd = 0.5 * (kl_pm + kl_qm)
    return jsd / np.log(base)



def make_bins(max_val, n_bins=50, n_tracked=15):
    tracked_edges = np.arange(1, n_tracked + 2)          # 1..n_tracked+1 -> n_tracked unit bins
    tail_len = n_bins - n_tracked

    if max_val >= n_bins:
        # enough distinct integers (>= n_bins) to give each bin >=1 on average
        tail_edges = np.geomspace(n_tracked + 1, max_val + 1, tail_len + 1)
    else:
        # not enough range for meaningful log spacing: unit-width linear bins instead
        tail_edges = np.arange(n_tracked + 1, n_tracked + 1 + tail_len + 1)

    edges = np.concatenate([tracked_edges, tail_edges[1:]])  # n_bins+1 edges, no duplicate
    right_edges = edges[1:]

    widths = edges[1:] - edges[:-1]
    centers = np.where(widths == 1, edges[:-1], np.sqrt(edges[:-1] * edges[1:]))
    return edges, right_edges, centers



def richards_decay(x, A, x0, k, nu):
    z = np.exp(-1 * k * (x - x0))
    return A * (1 - (1 + z) ** (-1 / nu))



class OutbreakExplosionError(Exception):
    """Raised when an outbreak's cumulative size is projected to exceed the
    allowed cap, so the caller can abandon this attempt immediately instead
    of continuing to grow it."""
    pass



# def generate_new_outbreak(
#     start_time: float,
#     end_time: float,
#     nbinom_R0: float,
#     nbinom_k: float,
#     gamma_alpha: float,
#     gamma_sigma: float,
#     eta: float,
#     sigmoid_slope: float,
#     sigmoid_center: float,
#     sigmoid_asymmetry: float,
#     nb_patient_zero: int = 1,
#     rng: np.random.Generator | None = None,
#     **kwargs
# ) -> tuple[list[float], list[int], list[float]]:
#     """Simulate a branching-process outbreak. Each new case independently
#     triggers its own, separate outbreak with probability eta; the infection
#     times of those triggering cases are returned as spawn_times."""

#     rng = rng or np.random.default_rng()

#     gamma_scale = gamma_sigma / gamma_alpha

#     infection_times = [start_time] * nb_patient_zero
#     nb_secondary_infections = []
#     spawn_times = []

#     current_patient = 0
#     while current_patient < len(infection_times):

#         R0 = richards_decay(x=infection_times[current_patient],
#                             A=nbinom_R0,
#                             x0=end_time * sigmoid_center,
#                             k=sigmoid_slope,
#                             nu=sigmoid_asymmetry)
#         nbinom_p = nbinom_k / (R0 + nbinom_k)
#         nb_new_cases = rng.negative_binomial(nbinom_k, nbinom_p)

#         new_times = infection_times[current_patient] + rng.gamma(
#             gamma_alpha, gamma_scale, size=nb_new_cases)
#         new_times = new_times[new_times < end_time].tolist()

#         nb_secondary_infections.append(len(new_times))
#         infection_times.extend(new_times)

#         spawns = rng.random(len(new_times)) < eta
#         spawn_times.extend(t for t, spawn in zip(new_times, spawns) if spawn)

#         current_patient += 1

#     # infection_times, nb_secondary_infections = zip(
#     #     *sorted(zip(infection_times, nb_secondary_infections), key=lambda pair: pair[0]))

#     return list(infection_times), list(nb_secondary_infections), spawn_times



def generate_new_outbreak(
    start_time: float,
    end_time: float,
    nbinom_R0: float,
    nbinom_k: float,
    gamma_alpha: float,
    gamma_sigma: float,
    eta: float,
    sigmoid_slope: float,
    sigmoid_center: float,
    sigmoid_asymmetry: float,
    max_size: int | None = None,
    nb_patient_zero: int = 1,
    rng: np.random.Generator | None = None,
    **kwargs
) -> tuple[list[float], list[int], list[float]]:
    """Simulate a branching-process outbreak. Each new case independently
    triggers its own, separate outbreak with probability eta; the infection
    times of those triggering cases are returned as spawn_times."""

    rng = rng or np.random.default_rng()
    gamma_scale = gamma_sigma / gamma_alpha

    # Wave 0: the patient-zero cohort
    wave_times = np.full(nb_patient_zero, start_time, dtype=float)

    all_times = [wave_times]          # one array per generation
    all_nb_secondary = []             # one array per generation (aligned with all_times)
    all_spawn_times = []              # one array per generation

    total = nb_patient_zero

    while wave_times.size:
        # --- vectorized offspring-count draw for the whole wave ---
        R0 = richards_decay(
            x=wave_times,
            A=nbinom_R0,
            x0=end_time * sigmoid_center,
            k=sigmoid_slope,
            nu=sigmoid_asymmetry,
        )
        nbinom_p = nbinom_k / (R0 + nbinom_k)
        nb_new_cases = rng.negative_binomial(nbinom_k, nbinom_p)   # (wave_size,)

        total_new = int(nb_new_cases.sum())

        # bail BEFORE allocating parent_times/offsets/candidate_times (size total_new)
        if max_size is not None and total + total_new > max_size:
            raise OutbreakExplosionError(
                f"projected size {total + total_new} exceeds max_size={max_size}"
            )

        if total_new == 0:
            all_nb_secondary.append(nb_new_cases)
            break

        # --- vectorized offspring-time draw for the whole wave at once ---
        # each parent's own infection time, repeated nb_new_cases[i] times
        parent_times = np.repeat(wave_times, nb_new_cases)
        offsets = rng.gamma(gamma_alpha, gamma_scale, size=total_new)
        candidate_times = parent_times + offsets

        keep = candidate_times < end_time
        new_times = candidate_times[keep]

        # per-parent secondary-infection counts, after the end_time filter
        # (need to re-bucket `keep` back by parent using the same repeat structure)
        parent_idx = np.repeat(np.arange(wave_times.size), nb_new_cases)
        kept_parent_idx = parent_idx[keep]
        nb_secondary = np.bincount(kept_parent_idx, minlength=wave_times.size)

        # spawn draws, vectorized over all kept new cases in this wave
        spawns = rng.random(new_times.size) < eta
        spawn_times = new_times[spawns]

        all_nb_secondary.append(nb_secondary)
        all_spawn_times.append(spawn_times)

        if new_times.size == 0:
            break

        all_times.append(new_times)
        wave_times = new_times

    infection_times = np.concatenate(all_times)
    nb_secondary_infections = np.concatenate(all_nb_secondary)
    spawn_times = np.concatenate(all_spawn_times) if all_spawn_times else np.array([])

    # order = np.argsort(infection_times)
    # infection_times = infection_times[order]
    # nb_secondary_infections = nb_secondary_infections[order]

    return infection_times.tolist(), nb_secondary_infections.tolist(), spawn_times.tolist()



def simulate_outbreaks_with_random_spawning(
    params: Params,
    rng: np.random.Generator | None = None,
) -> tuple[list[float], list[int], list[int]]:
    """Simulate a founding outbreak plus any independently spawned outbreaks
    (each new case triggers a new outbreak with probability eta).

    Returns (infection_times, nb_secondary_infections, outbreak_id),
    all three lists synchronized by individual, and outbreak_id == 0 for the
    founding outbreak.
    """

    rng = rng or np.random.default_rng()

    # keep re-rolling the founding outbreak until it doesn't go extinct immediately
    infection_times: list[float] = [0.0]
    nb_secondary_infections: list[int] = [0]
    spawn_times: list[float] = []

    while True:
        try:
            infection_times, nb_secondary_infections, spawn_times = generate_new_outbreak(
                start_time=0, nb_patient_zero=1, rng=rng,
                max_size=params["max_outbreak_size"], **params)
        except OutbreakExplosionError:
            eta, R0, k = float(params["eta"]), float(params["nbinom_R0"]), float(params["nbinom_k"]) # pyright: ignore[reportTypedDictNotRequiredAccess]
            print(f"  Warning 1: Max outbreak size reached for {eta=:.8f}, {R0=:.6f}, {k=:.6f}")
            return [0.0], [0], [0]
        if len(infection_times) == 1:
            continue
        break

    outbreak_id: list[int] = [0] * len(infection_times)
    nb_outbreaks = 1
    pending_seeds: deque[float] = deque(spawn_times)

    while pending_seeds:
        seed_time = pending_seeds.popleft()
        try:
            new_times, new_secondary, new_spawns = generate_new_outbreak(
                start_time=seed_time, nb_patient_zero=1, rng=rng,
                max_size=params["max_outbreak_size"] - len(infection_times),  # remaining budget
                **params)
        except OutbreakExplosionError:
            eta, R0, k = float(params["eta"]), float(params["nbinom_R0"]), float(params["nbinom_k"]) # pyright: ignore[reportTypedDictNotRequiredAccess]
            print(f"  Warning 2: Max outbreak size reached for {eta=:.8f}, {R0=:.6f}, {k=:.6f}")
            return [0.0], [0], [0]

        if len(new_times) == 1:
            continue

        infection_times.extend(new_times)
        nb_secondary_infections.extend(new_secondary)
        outbreak_id.extend([nb_outbreaks] * len(new_times))
        pending_seeds.extend(new_spawns)

        nb_outbreaks += 1

        if len(infection_times) > params["max_outbreak_size"]:
            eta, R0, k = float(params["eta"]), float(params["nbinom_R0"]), float(params["nbinom_k"]) # pyright: ignore[reportTypedDictNotRequiredAccess]
            print(f"  Warning 3: Max outbreak size reached for {eta=:.8f}, {R0=:.6f}, {k=:.6f}")
            return [0.0], [0], [0]

    # infection_times, nb_secondary_infections, outbreak_id = map(
    #     list, zip(*sorted(zip(infection_times, nb_secondary_infections, outbreak_id), key=lambda t: t[0]))
    # )
    order = np.argsort(infection_times)
    infection_times = np.asarray(infection_times)[order].tolist()
    nb_secondary_infections = np.asarray(nb_secondary_infections)[order].tolist()
    outbreak_id = np.asarray(outbreak_id)[order].tolist()

    return infection_times, nb_secondary_infections, outbreak_id



def simulate_outbreak(sim_id: int,
                      params: Params,
                      rng: np.random.Generator | None = None,
) -> list:

    rng = rng or np.random.default_rng()

    new_records = []

    nb_attempts = 0
    while True:
        infection_times, nb_secondary_infections, outbreak_ids = simulate_outbreaks_with_random_spawning(params, rng)

        if len(infection_times) > params["min_outbreak_size"]:
            infection_times = np.asarray(infection_times)
            nb_secondary_infections = np.asarray(nb_secondary_infections)
            outbreak_ids = np.asarray(outbreak_ids)
            break

        if nb_attempts > params["max_nb_attempts"]:
            eta, R0, k = float(params["eta"]), float(params["nbinom_R0"]), float(params["nbinom_k"]) # pyright: ignore[reportTypedDictNotRequiredAccess]
            print(f"  Warning 4: Max number of attempts reached for {eta=:.8f}, {R0=:.6f}, {k=:.6f}")
            return []

        nb_attempts += 1

    i1 = int(1 * len(infection_times) / 3)
    i2 = int(2 * len(infection_times) / 3)
    t1 = infection_times[i1]
    t2 = infection_times[i2]

    meta = {
        "sim_id": sim_id,
        "R0":  params["nbinom_R0"], # pyright: ignore[reportTypedDictNotRequiredAccess]
        "k":   params["nbinom_k"], # pyright: ignore[reportTypedDictNotRequiredAccess]
        "eta": params["eta"], # pyright: ignore[reportTypedDictNotRequiredAccess]
        "t1": t1,
        "t2": t2,
    }

    # New cases
    counts, _ = np.histogram(infection_times, bins=params["time_bin_edges"]) # pyright: ignore[reportTypedDictNotRequiredAccess]

    new_records.append({
        **meta,
        "dist_type": "new_cases",
        **{f"p_{k}": counts[k-1] for k in range(1, params["nb_bins"]+1)}
    })

    # Secondary infections
    edges, right_edges, centers = make_bins(max_val=nb_secondary_infections.max(), n_bins=params["nb_bins"], n_tracked=15)

    new_records.append({
        **meta,
        "dist_type": "right_edges",
        **{f"p_{k}": right_edges[k-1] for k in range(1, params["nb_bins"]+1)}
    })

    new_records.append({
        **meta,
        "dist_type": "centers",
        **{f"p_{k}": centers[k-1] for k in range(1, params["nb_bins"]+1)}
    })

    segments = {
        "sec_inf_full": nb_secondary_infections,
        "sec_inf_A": nb_secondary_infections[:i1],
        "sec_inf_B": nb_secondary_infections[i1:i2],
        "sec_inf_C": nb_secondary_infections[i2:],
    }
    for dist_type, seg in segments.items():
        subset = seg[seg > 0]
        if len(subset) == 0:
            eta, R0, k = float(params["eta"]), float(params["nbinom_R0"]), float(params["nbinom_k"]) # pyright: ignore[reportTypedDictNotRequiredAccess]
            print(f"  Warning 5: Window {dist_type} is empty for {eta=:.8f}, {R0=:.6f}, {k=:.6f}")
            return []
        counts, _ = np.histogram(subset, bins=edges)
        new_records.append({
            **meta,
            "dist_type": dist_type,
            **{f"p_{k}": counts[k-1] for k in range(1, params["nb_bins"]+1)}
        })


    return new_records



def plot_sigmoid(params: Params) -> None:

    fig, ax = plt.subplots()

    xx = np.arange(0, params["end_time"])

    yy = richards_decay(xx,
                        A=1,
                        x0=params["end_time"] * params["sigmoid_center"],
                        k=params["sigmoid_slope"],
                        nu=params["sigmoid_asymmetry"])

    ax.plot(xx, yy)

    ax.set_xlabel("input value")
    ax.set_ylabel("output value")

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(data_dir / f"{params['name']}-sigmoid.pdf")



def plot_outbreak_summary(
    df,
    R0: float,
    k: float,
    eta: float,
    js_pval: float,
    sim_id: int,
    end_time: float,
    time_bin_centers: list[float],
    dist_cols: list[str],
    **kwargs
) -> plt.Figure: # pyright: ignore[reportPrivateImportUsage]



    fig = plt.figure(figsize=(10, 7))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1])

    axT1 = fig.add_subplot(gs[0, :])
    axB_A = fig.add_subplot(gs[1, 0])
    axB_B = fig.add_subplot(gs[1, 1], sharey=axB_A)
    axB_C = fig.add_subplot(gs[1, 2], sharey=axB_A)


    ### =============================
    ### Top plot

    # New cases
    paramsT1a = {
        "color": "#545454",
        "linewidth": 0.5,
        "linestyle": "--",
        "marker": "o",
        "markersize": 5,
        "markeredgecolor": "#4C72B0",
        "markerfacecolor": "None",
        "markeredgewidth": 1.5,
    }

    paramsT1b = {
        "color": "#545454",
        "linewidth": 1.0,
        "linestyle": "--",
    }

    row = df.query(f"sim_id == {sim_id} and dist_type == 'new_cases'")

    infection_counts = row[dist_cols].to_numpy().flatten()

    axT1.plot(time_bin_centers, infection_counts, label=r"new infections", **paramsT1a)
    total_nb_infections = int(infection_counts.sum())

    axT1.set_xlabel(r"time [days]")
    axT1.set_ylabel(r"number of new infections [-]")

    # Periods
    y2 = 1.1 * np.max(infection_counts)
    x0 = 0
    x1 = row["t1"].item()
    x2 = row["t2"].item()
    x3 = end_time
    axT1.plot(np.asarray([x1, x1]), np.asarray([0, y2]), **paramsT1b)
    axT1.plot(np.asarray([x2, x2]), np.asarray([0, y2]), **paramsT1b)

    axT1.annotate(text=r"A", xy=((x0+x1)/2, y2), ha="center", va="top")
    axT1.annotate(text=r"B", xy=((x1+x2)/2, y2), ha="center", va="top")
    axT1.annotate(text=r"C", xy=((x2+x3)/2, y2), ha="center", va="top")
    axT1.annotate(text=rf"total cases: {total_nb_infections}", xy=(x3, y2), ha="right", va="top")
    axT1.annotate(text=rf"$R_0$: {R0:.1f}", xy=(x3, 0.9*y2), ha="right", va="top")
    axT1.annotate(text=rf"$k$: {k:.5f}", xy=(x3, 0.8*y2), ha="right", va="top")
    axT1.annotate(text=rf"$\eta$: {eta:.5f}", xy=(x3, 0.7*y2), ha="right", va="top")
    axT1.annotate(text=rf"$p$: {js_pval:.6f}", xy=(x3, 0.6*y2), ha="right", va="top")


    ### =============================
    ### Bottom plots

    paramsB1 = {
        "linestyle": "None",
        "marker": "o",
        "markersize": 5,
        "markeredgecolor": "#4C72B0",
        "markerfacecolor": "None",
        "markeredgewidth": 1.5,
    }

    paramsB2 = {
        "linestyle": "None",
        "marker": "x",
        "markersize": 5,
        "markeredgecolor": "#C44E52",
        "markerfacecolor": "None",
        "markeredgewidth": 1.5,
    }

    secinf_bin_centers = df.query(f"sim_id == {sim_id} and dist_type == 'centers'")[dist_cols].to_numpy().flatten()
    secinf_bin_edges = np.append(1, df.query(f"sim_id == {sim_id} and dist_type == 'right_edges'")[dist_cols].to_numpy().flatten())

    # Full distribution
    full_dist = df.query(f"sim_id == {sim_id} and dist_type == 'sec_inf_full'")[dist_cols].to_numpy().flatten()
    full_dist = to_density(full_dist, secinf_bin_edges)


    # First period (A)
    sub_dist = df.query(f"sim_id == {sim_id} and dist_type == 'sec_inf_A'")[dist_cols].to_numpy().flatten()
    sub_dist = to_density(sub_dist, secinf_bin_edges)

    axB_A.plot(secinf_bin_centers, full_dist, **paramsB2, label=r"whole data")
    axB_A.plot(secinf_bin_centers, sub_dist, **paramsB1, label=r"this period")

    axB_A.annotate(text=r"A", xy=(-0.05, 1), xycoords="axes fraction", ha="right", va="top")

    axB_A.set_xlabel(r"number of secondary infections [-]")
    axB_A.set_ylabel(r"proportion of cases [-]")
    axB_A.set_xscale("log")
    axB_A.set_yscale("log")


    # Second period (B)
    sub_dist = df.query(f"sim_id == {sim_id} and dist_type == 'sec_inf_B'")[dist_cols].to_numpy().flatten()
    sub_dist = to_density(sub_dist, secinf_bin_edges)

    axB_B.plot(secinf_bin_centers, full_dist, **paramsB2)
    axB_B.plot(secinf_bin_centers, sub_dist, **paramsB1)

    axB_B.annotate(text=r"B", xy=(-0.05, 1), xycoords="axes fraction", ha="right", va="top")

    axB_B.set_xlabel(r"number of secondary infections [-]")
    axB_B.set_xscale("log")


    # Third period (C)
    sub_dist = df.query(f"sim_id == {sim_id} and dist_type == 'sec_inf_C'")[dist_cols].to_numpy().flatten()
    sub_dist = to_density(sub_dist, secinf_bin_edges)

    axB_C.plot(secinf_bin_centers, full_dist, **paramsB2)
    axB_C.plot(secinf_bin_centers, sub_dist, **paramsB1)

    axB_C.annotate(text=r"C", xy=(-0.05, 1), xycoords="axes fraction", ha="right", va="top")

    axB_C.set_xlabel(r"number of secondary infections [-]")
    axB_C.set_xscale("log")


    # Legend
    axB_A.legend(fontsize="x-small")


    return fig



def compare_nested(hist_A,
                   hist_B,
                   n_perm: int=25_000,
                   rng: np.random.Generator | None = None,
) -> dict:
    """
    Compare A against B \\ A, with permutation p-values for both
    Wasserstein distance and JS divergence.

    Parameters
    ----------
    hist_A, hist_B : 1D int arrays of length n_bins (e.g. 100, for values
        1..100). hist_A's underlying sample must be a subset of hist_B's.
    n_perm : number of permutation draws for the null distribution.
    seed : for reproducibility.

    Returns
    -------
    dict with observed statistics, permutation p-values, and the null
    distributions (in case you want to plot them).
    """

    # Compare two empirical distributions given as histograms (frequency counts
    # per integer value), where sample A is entirely contained in sample B.
    #
    # Correct comparison group is B \\ A (the complement), not B itself, since
    # A's data points are literally part of B's — comparing A to B directly
    # mixes A with itself and attenuates any real difference.
    #
    # Both distance measures (Wasserstein-1 / earth mover's distance, and
    # Jensen-Shannon divergence) are computed directly from count arrays, and
    # significance is obtained via a permutation test that resamples pseudo-A
    # subsets from the pooled B counts without replacement (multivariate
    # hypergeometric draws), matching the actual nested sampling structure.

    hist_A = np.asarray(hist_A, dtype=np.int64)
    hist_B = np.asarray(hist_B, dtype=np.int64)

    n = hist_A.sum()          # size of A
    N = hist_B.sum()          # size of B
    hist_rest = hist_B - hist_A     # B \ A — the correct reference group

    if np.any(hist_rest < 0):
        raise ValueError(
            "hist_A exceeds hist_B in at least one bin — A is not "
            "actually a subset of B in this data."
        )

    # --- Observed statistics: A vs. B \ A ---
    # obs_w = float(wasserstein_from_hist(hist_A, hist_rest))
    obs_js = float(js_divergence(hist_A, hist_rest))

    # --- Permutation null ---
    # Repeatedly draw a random subset of size n from the pooled B counts,
    # without replacement (multivariate hypergeometric), and compare it to
    # its own complement. This is exact under the null "membership in A
    # vs. not is unrelated to value," and correctly reflects that A's
    # points are drawn from the same pool as B \ A rather than being an
    # independent sample.
    rng = rng or np.random.default_rng()
    pseudo_A = rng.multivariate_hypergeometric(hist_B, int(n), size=n_perm)  # (n_perm, n_bins)
    pseudo_rest = hist_B[None, :] - pseudo_A

    # null_w = wasserstein_from_hist(pseudo_A, pseudo_rest)
    null_js = js_divergence(pseudo_A, pseudo_rest)

    # +1 correction: standard unbiased permutation p-value estimator
    # p_w = (np.sum(null_w >= obs_w) + 1) / (n_perm + 1)
    p_js = (np.sum(null_js >= obs_js) + 1) / (n_perm + 1)

    percentiles=[2.5, 16, 50, 84, 97.5]
    # null_w = np.asarray(null_w, dtype=float)
    # null_w_pct = np.percentile(null_w, percentiles)
    null_js = np.asarray(null_js, dtype=float)
    null_js_pct = np.percentile(null_js, percentiles)

    return {
        # "w_obs": obs_w,
        # "w_pval": p_w,
        # "w_null_avg": null_w.mean(),
        # "w_null_025": null_w_pct[0],
        # "w_null_160": null_w_pct[1],
        # "w_null_500": null_w_pct[2],
        # "w_null_840": null_w_pct[3],
        # "w_null_975": null_w_pct[4],
        "js_obs": obs_js,
        "js_pval": p_js,
        "js_null_avg": null_js.mean(),
        "js_null_025": null_js_pct[0],
        "js_null_160": null_js_pct[1],
        "js_null_500": null_js_pct[2],
        "js_null_840": null_js_pct[3],
        "js_null_975": null_js_pct[4],
    }








if __name__ == "__main__":

    ### ==================================================
    ### Parameters

    params: Params = {
        "name": "params01",
        "nb_bins": 100,
        "gamma_alpha": 2.53,
        "gamma_sigma": 10.9,
        "sigmoid_slope": 1. / 50,
        "sigmoid_center": 1. / 4,
        "sigmoid_asymmetry": 0.3,
        "end_time": 500,
        "min_outbreak_size": 1e4,
        "max_outbreak_size": 1e7,
        # "max_nb_attempts": 50,
        "max_nb_attempts": 10,
    } # pyright: ignore[reportAssignmentType]

    etas = np.logspace(-7, -1, 2*6+1)
    R0s  = np.arange(0.4, 3.4, 0.05)
    ks   = np.logspace(-4, 1, 4*5+1)
    param_vals = list(itertools.product(etas, R0s, ks))

    complete_and_save_params(params)
    plot_sigmoid(params)


    ### ==================================================
    ### Simulations and analysis

    rng = np.random.default_rng()

    hist_path = Path("data") / f"{params['name']}-histograms.parquet"
    if hist_path.exists():
        hist_df = pd.read_parquet(hist_path)
    else:
        hist_df = pd.DataFrame(columns=params["meta_cols"] + params["dist_cols"]) # pyright: ignore[reportTypedDictNotRequiredAccess]

    stat_path = Path("data") / f"{params['name']}-statistics.parquet"
    if stat_path.exists():
        stat_df = pd.read_parquet(stat_path)
    else:
        stat_df = pd.DataFrame(columns=params["stat_cols"]) # pyright: ignore[reportTypedDictNotRequiredAccess]

    nb_sim = int(hist_df["sim_id"].max()) if not hist_df.empty else 0


    for ii in range(150):

        rng.shuffle(param_vals)

        for eta, R0, k in param_vals:

            params["eta"]       = eta
            params["nbinom_R0"] = R0
            params["nbinom_k"]  = k

            if len(stat_df.query(f"R0 == {R0} and k == {k}")) < 128:

                # print(f"{eta=:.8f}, {R0=:.6f}, {k=:.6f}")

                nb_sim += 1 # pyright: ignore[reportPossiblyUnboundVariable]
                new_hist = simulate_outbreak(nb_sim, params, rng)
                if new_hist:
                    new_hist_df = pd.DataFrame.from_records(new_hist)
                    hist_df = pd.concat([hist_df, new_hist_df], ignore_index=True) # pyright: ignore[reportPossiblyUnboundVariable]
                    hist_df.to_parquet(hist_path, compression="zstd")

                    hist_A = new_hist_df.query(f"sim_id == {nb_sim} and dist_type == 'sec_inf_C'")[params["dist_cols"]].to_numpy().flatten() # pyright: ignore[reportTypedDictNotRequiredAccess]
                    hist_B = new_hist_df.query(f"sim_id == {nb_sim} and dist_type == 'sec_inf_full'")[params["dist_cols"]].to_numpy().flatten() # pyright: ignore[reportTypedDictNotRequiredAccess]
                    results = compare_nested(hist_A, hist_B, rng=rng)
                    js_pval = results["js_pval"]
                    meta = {"sim_id": nb_sim, "R0": R0, "k": k, "eta": eta,}
                    new_stat_df = pd.DataFrame.from_records([{**meta, **results}])
                    stat_df = pd.concat([stat_df, new_stat_df], ignore_index=True)
                    stat_df.to_parquet(stat_path, compression="zstd")
