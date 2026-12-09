import warnings

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from src.models.pca_dbn_hard import ObservedDBN


class NoisyMax:
    """The severity is the maximum of independent causes and a leak."""

    def __init__(self, parent_count):
        self.parent_count = parent_count
        self.factor_count = 1 + 2 * parent_count

    def _selected_factors(self, x):
        return np.column_stack((np.zeros(len(x), dtype=int),
                                np.where(x > 0, 2 * np.arange(self.parent_count) + x, self.factor_count)))

    def _cdf(self, parameters, selected):
        first, extra = parameters.reshape(2, self.factor_count)
        second = first + (1 - first) * extra
        return np.column_stack((
            np.r_[first, 1][selected].prod(axis=1),
            np.r_[second, 1][selected].prod(axis=1),
        ))

    def predict(self, x):
        cdf = self._cdf(self.parameters_, self._selected_factors(np.atleast_2d(x)))
        return np.diff(np.column_stack((np.zeros(len(cdf)), cdf, np.ones(len(cdf)))), axis=1)

    def fit(self, x, y):
        cells, inverse = np.unique(x, axis=0, return_inverse=True)
        counts = np.zeros((len(cells), 3))
        np.add.at(counts, (inverse, y), 1)
        selected = self._selected_factors(cells)
        width = self.factor_count

        def objective(parameters):
            first, extra = parameters.reshape(2, width)
            second = first + (1 - first) * extra
            cdf = self._cdf(parameters, selected)
            probs = np.diff(np.column_stack((np.zeros(len(cdf)), cdf, np.ones(len(cdf)))), axis=1)
            probs = np.maximum(probs, np.finfo(float).tiny)
            ratios = counts / probs
            scores = (ratios[:, :-1] - ratios[:, 1:]) * cdf
            gradient = []
            for vector in scores.T:
                summed = np.bincount(selected.ravel(), weights=np.repeat(vector, selected.shape[1]),
                                     minlength=width + 1)
                gradient.append(summed[:width])
            g0, g1 = gradient
            grad = np.r_[g0 / first + g1 * (1 - extra) / second, g1 * (1 - first) / second]
            return -np.sum(counts * np.log(probs)), -grad

        start = np.full(2 * width, 0.86)
        self.result_ = minimize(objective, start, jac=True, method="L-BFGS-B",
                                bounds=[(1e-4, 1 - 1e-4)] * len(start),
                                options={"maxiter": 2500, "maxcor": 20, "ftol": 1e-9})
        if not np.isfinite(self.result_.fun):
            raise FloatingPointError("Nonfinite Noisy-MAX likelihood")
        if not self.result_.success:
            warnings.warn(f"Noisy-MAX optimizer: {self.result_.message}", RuntimeWarning, stacklevel=2)
        self.parameters_ = self.result_.x
        return self

    def full_table(self):
        shape = (3,) * self.parent_count
        configurations = np.indices(shape, dtype=np.int8).reshape(self.parent_count, -1).T
        return self.predict(configurations).reshape(shape + (3,))


def fit_noisy_pair(training, parents, target, index=None):
    x0, xt, y0, yt = [], [], [], []
    for trajectory in training:
        values = trajectory[target] if index is None else trajectory[target][:, index]
        parent_states = trajectory["Z"][:, parents] if index is not None else trajectory["A"]
        x0.append(parent_states[0])
        xt.append(np.column_stack((parent_states[1:], values[:-1])))
        y0.append(values[0])
        yt.append(values[1:])
    count = len(parents)
    return (NoisyMax(count).fit(np.stack(x0), np.asarray(y0)),
            NoisyMax(count + 1).fit(np.concatenate(xt), np.concatenate(yt)))


class RawDBNNoisyMax(ObservedDBN):
    state_key = "raw_states"

    @threadpool_limits.wrap(limits=1)
    def fit_upper(self, training):
        pairs = [fit_noisy_pair(training, parents, "A", j) for j, parents in enumerate(self.parents)]
        self.noisy_initial, self.noisy_transition = map(list, zip(*pairs))
        self.noisy_capability = fit_noisy_pair(training, range(len(self.parents)), "C")
        self.c_init, self.c_trans = (model.full_table() for model in self.noisy_capability)

    def activity_row(self, j, bottom, transition):
        if transition:
            states = np.column_stack((np.broadcast_to(bottom, (3, len(bottom))), np.arange(3)))
            return self.noisy_transition[j].predict(states)
        return self.noisy_initial[j].predict(np.asarray(bottom))[0]

    def count_free_parameters(self):
        gates = [*self.noisy_initial, *self.noisy_transition, *self.noisy_capability]
        return 8 * len(self.pi_Z) + sum(len(gate.parameters_) for gate in gates)
