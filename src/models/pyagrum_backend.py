from time import perf_counter

import numpy as np

try:
    import pyagrum as gum
except ImportError:
    import pyAgrum as gum


def assign_table(network, variable, names, values):
    """Align NumPy's named axes with the reversed storage order of a pyAgrum tensor."""
    potential = network.cpt(variable)
    storage = list(reversed(potential.names))
    potential.fillWith(np.asarray(values).transpose([names.index(name) for name in storage]).ravel())


def previous_chain(network, names, joint):
    for j, name in enumerate(names):
        for parent in names[:j]:
            network.addArc(parent, name)
        marginal = joint.sum(axis=tuple(range(j + 1, joint.ndim)))
        totals = marginal.sum(axis=-1, keepdims=True)
        conditional = np.divide(marginal, totals, out=np.full_like(marginal, 1 / 3), where=totals > 0)
        assign_table(network, name, names[:j + 1], conditional)


def build_slice(model, prior, observed_bottom=None):
    """Build the exact 2TBN, with hard bottom variables already conditioned when present."""
    soft = observed_bottom is None
    bottom = [f"Z{j}" for j in range(len(model.pi_Z))] if soft else []
    activities = [f"A{j}" for j in range(len(model.parents))]
    current = [*bottom, *activities, "C"]
    previous = [f"{name}_prev" for name in current] if prior is not None else []
    bn = gum.BayesNet("PCA_DBN")
    for name in [*previous, *current]:
        bn.add(gum.LabelizedVariable(name, name, 3))
    if previous:
        previous_chain(bn, previous, prior)

    def add_family(name, parents, initial, transition):
        family = list(parents)
        if previous:
            family.append(f"{name}_prev")
        for parent in family:
            bn.addArc(parent, name)
        assign_table(bn, name, [*family, name], transition if previous else initial)

    for j, name in enumerate(bottom):
        add_family(name, [], model.pi_Z[j], model.T_Z[j])
    for j, name in enumerate(activities):
        parents = model.parents[j]
        if soft:
            add_family(name, [bottom[index] for index in parents], model.a_init[j], model.a_trans[j])
        else:
            observed = tuple(observed_bottom[index] for index in parents)
            row = model.activity_row(j, observed, bool(previous))
            add_family(name, [], row, row)
    add_family("C", activities, model.c_init, model.c_trans)
    return bn, bottom, current


def pyagrum_filter(model, evidence, states=None, failed_at=None):
    probability, delays, prior = [], [], None
    size = model.inference_profile()["conditioned_interface_states"]
    if size > model.settings["max_clique_states"] or 8 * size ** 2 > model.settings["max_memory_mb"] * 1e6:
        raise MemoryError(f"Generic pyAgrum 2TBN working bound exceeded ({size} interface states)")
    for t, step in enumerate(evidence):
        started = perf_counter()
        network, bottom, names = build_slice(model, prior, states[t] if states is not None else None)
        inference = gum.LazyPropagation(network)
        inference.setNumberOfThreads(1)
        for name, likelihood in zip(bottom, step):
            inference.addEvidence(name, likelihood.tolist())
        if t == failed_at:
            inference.addEvidence("C", 2)
        target = set(names)
        inference.addJointTarget(target)
        inference.makeInference()
        prior = inference.jointPosterior(target).reorganize(list(reversed(names))).toarray()
        probability.append(prior.reshape(-1, 3).sum(axis=0))
        delays.append((perf_counter() - started) * 1000)
        if delays[-1] > 1000 * model.settings["timeout_seconds"]:
            raise TimeoutError(f"pyAgrum exceeded its per-step time limit at step {t}")
        if t == failed_at:
            break
    return np.asarray(probability), delays, prior
