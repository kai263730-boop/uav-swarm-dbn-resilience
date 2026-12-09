from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from src.models.em_learner import FixedEmissionStructuredEM


def test_forward_backward_agrees_with_enumeration():
    model = FixedEmissionStructuredEM(2, [[1, 0]])
    rng = np.random.default_rng(17)
    model.cpt_A_init[0] = rng.dirichlet([2, 2, 2], size=(3, 3))
    model.cpt_A_trans[0] = rng.dirichlet([2, 2, 2], size=(3, 3, 3))
    observations = np.array([[0], [1], [2]])
    likelihood = rng.dirichlet([2, 2, 2], size=(3, 2))
    b = model._compute_emission_matrix(likelihood, observations)
    prior, transition = model._kron_list(model.pi_Z), model._kron_list(model.T_Z)
    gamma, xi, ll = model._forward_backward(prior, transition, b.copy())
    expected_gamma, expected_xi = np.zeros_like(gamma), np.zeros_like(xi)
    total = 0.0
    for seq in product(range(9), repeat=3):
        weight = prior[seq[0]]
        for t, state in enumerate(seq):
            a, b_state = divmod(state, 3)
            activity = observations[t, 0]
            family = (b_state, a)
            if t:
                weight *= transition[seq[t - 1], state] * model.cpt_A_trans[0][
                    family + (observations[t - 1, 0], activity)
                ]
            else:
                weight *= model.cpt_A_init[0][family + (activity,)]
            weight *= likelihood[t, 0, a] * likelihood[t, 1, b_state]
        total += weight
        for t, state in enumerate(seq):
            expected_gamma[t, state] += weight
            if t:
                expected_xi[seq[t - 1], state] += weight
    np.testing.assert_allclose(gamma, expected_gamma / total)
    np.testing.assert_allclose(xi, expected_xi / total)
    np.testing.assert_allclose(ll, np.log(total))


def test_em_improves_likelihood_and_map_objective_on_fixture():
    rng = np.random.default_rng(245)
    labels = [rng.integers(0, 3, (30, 1)) for _ in range(12)]
    emissions = [np.eye(3)[a] * .88 + .04 for a in labels]
    with threadpool_limits(limits=1):
        fit = FixedEmissionStructuredEM(1, [[0]]).fit(emissions, labels, max_iter=14, tol=1e-8)
    assert len(fit.ll_history) > 3
    assert np.min(np.diff(fit.ll_history)) > -1e-8
    assert np.min(np.diff(fit.objective_history)) > -1e-8
    for values in [*fit.pi_Z, *fit.T_Z, *fit.cpt_A_init, *fit.cpt_A_trans]:
        np.testing.assert_allclose(values.sum(axis=-1), 1)
