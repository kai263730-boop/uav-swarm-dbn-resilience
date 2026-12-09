import logging
from time import perf_counter

import numpy as np


LOGGER = logging.getLogger(__name__)


def change_axis(array, transition, axis):
    moved = np.moveaxis(array, axis, -1)
    return np.moveaxis(moved @ transition, -1, axis)


def update_capability(before, table):
    return np.einsum("...ijkp,ijkpc->...ijkc", before, table, optimize=False)


def joint_initial(bottom_weights, activities, capability):
    result = np.asarray(bottom_weights)
    for position, table in enumerate(activities):
        expanded = table.reshape((*result.shape[:result.ndim - position], *([1] * position), 3))
        result = result[..., None] * expanded
    return result[..., None] * capability


def exact_joint_filter(model, evidence, states=None, failed_at=None, return_activity=False):
    """Exact elimination for the two-slice model; only one joint belief survives a step."""
    k, m = len(model.pi_Z), len(model.parents)
    soft = states is None
    if soft:
        bottom_shape = (3,) * k
        indices = np.indices(bottom_shape, sparse=True)
        # Broadcast only the parent axes belonging to the current family.
        activity_tables = []
        for j, parents in enumerate(model.parents):
            families = tuple(indices[pc] for pc in parents)
            activity_tables.append(tuple(np.broadcast_to(table[families], bottom_shape + suffix)
                                         for table, suffix in ((model.a_init[j], (3,)),
                                                               (model.a_trans[j], (3, 3)))))
        initial_bottom = np.ones(bottom_shape)
        for j in range(k):
            initial_bottom *= model.pi_Z[j].reshape((1,) * j + (3,) + (1,) * (k - j - 1))
    else:
        bottom_shape = ()
    forecasts = np.empty((len(evidence), 3))
    activity_forecasts = np.empty((len(evidence), 3 ** m)) if return_activity else None
    delays = []
    limit = model.settings["timeout_seconds"]
    for t, step in enumerate(evidence):
        started = perf_counter()
        if soft:
            evidence_product = np.ones(bottom_shape)
            for j, likelihood in enumerate(step):
                evidence_product *= likelihood.reshape((1,) * j + (3,) + (1,) * (k - j - 1))
            activity = [tables[t > 0] for tables in activity_tables]
        else:
            activity = [model.activity_row(j, tuple(states[t, pc] for pc in parents), t > 0)
                        for j, parents in enumerate(model.parents)]
        if t == 0:
            bottom = initial_bottom * evidence_product if soft else np.array(1.0)
            belief = joint_initial(bottom, activity, model.c_init)
        else:
            if soft:
                for j in range(k):
                    belief = change_axis(belief, model.T_Z[j], j)
                belief *= evidence_product[..., None, None, None, None]
                zones = 3 ** k
                # Batch by current bottom configuration while leaving the other axes intact.
                belief = belief.reshape((zones,) + (3,) * (m + 1))
                for j, table in enumerate(activity):
                    moved = np.moveaxis(belief, j + 1, -1)
                    updated = moved.reshape(zones, -1, 3) @ table.reshape(zones, 3, 3)
                    belief = np.moveaxis(updated.reshape(moved.shape), -1, j + 1)
                belief = belief.reshape(bottom_shape + (3,) * (m + 1))
            else:
                for j, table in enumerate(activity):
                    belief = change_axis(belief, table, j)
            belief = update_capability(belief, model.c_trans)
        if t == failed_at:
            belief[..., :2] = 0
        normalizer = belief.sum()
        if normalizer <= 0 or not np.isfinite(normalizer):
            raise FloatingPointError(f"Impossible filtering evidence at step {t}")
        belief /= normalizer
        forecasts[t] = belief.reshape(-1, 3).sum(axis=0)
        if return_activity:
            if soft:
                activity_forecasts[t] = belief.sum(axis=(*range(k), belief.ndim - 1)).reshape(-1)
            else:
                activity_forecasts[t] = belief.sum(axis=-1).reshape(-1)
        delays.append((perf_counter() - started) * 1000)
        if delays[-1] > 1000 * limit:
            raise TimeoutError(f"Exact inference exceeded {limit:g} seconds at step {t}")
        if t == failed_at:
            if return_activity:
                return forecasts[:t + 1], delays, belief, activity_forecasts[:t + 1]
            return forecasts[:t + 1], delays, belief
    if return_activity:
        return forecasts, delays, belief, activity_forecasts
    return forecasts, delays, belief


def likelihood_weighting(model, states):
    """Sequential likelihood weighting (particle filter) for hard bottom evidence."""
    rng = np.random.default_rng(model.seed)
    draws = model.settings["samples"]
    upper = np.zeros((draws, len(model.parents)), dtype=np.int8)
    capability = np.zeros(draws, dtype=np.int8)
    output, delays = [], []
    for t, z in enumerate(states):
        started = perf_counter()
        for j, parents in enumerate(model.parents):
            probability = model.activity_row(j, tuple(z[pc] for pc in parents), t > 0)
            if t:
                probability = probability[upper[:, j]]
            upper[:, j] = (rng.random((draws, 1)) > np.cumsum(probability, axis=-1)[..., :2]).sum(axis=-1)
        table = model.c_trans[tuple(upper.T) + (capability,)] if t else model.c_init[tuple(upper.T)]
        output.append(table.mean(axis=0))
        capability = (rng.random((draws, 1)) > np.cumsum(table, axis=-1)[..., :2]).sum(axis=-1)
        # Observed bottom-transition weights are identical across particles and cancel.
        delays.append((perf_counter() - started) * 1000)
    return np.asarray(output), delays


def moral_clique_estimate(parents, k):
    """Min-fill estimate of induced cliques for the full, unconditioned 2TBN."""
    m = len(parents)
    nodes = k + m + 1
    graph = [set() for _ in range(2 * nodes)]
    families = [*(tuple() for _ in range(k)), *parents, tuple(range(k, k + m))]
    for offset in (0, nodes):
        for child, family in enumerate(families):
            scope = [offset + child, *(offset + parent for parent in family)]
            if offset:
                scope.append(child)
            for node in scope:
                graph[node].update(other for other in scope if other != node)
    remaining = set(range(2 * nodes))
    largest = 0
    while remaining:
        def cost(node):
            neighbors = sorted(graph[node])
            missing = sum(right not in graph[left] for i, left in enumerate(neighbors)
                          for right in neighbors[i + 1:])
            return missing, len(neighbors), node
        node = min(remaining, key=cost)
        neighbors = graph[node]
        largest = max(largest, len(neighbors) + 1)
        for left in neighbors:
            graph[left].remove(node)
            graph[left].update(right for right in neighbors if right != left)
        remaining.remove(node)
    return largest, 3 ** largest
