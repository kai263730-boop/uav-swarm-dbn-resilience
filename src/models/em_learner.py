import numpy as np


def smoothed_rows(counts, alpha):
    adjusted = counts + alpha
    return adjusted / adjusted.sum(axis=-1, keepdims=True)


def state_counts(trajectories, target, parent_pairs, alpha=1.0):
    """Count CPT rows, in the specified same-slice order followed by self-lag."""
    initial = np.zeros((3,) * (len(parent_pairs) + 1))
    transition = np.zeros((3,) * (len(parent_pairs) + 2))
    for data in trajectories:
        states = data[target[0]][..., target[1]] if target[1] is not None else data[target[0]]
        parents = [data[key][:, index] for key, index in parent_pairs]
        initial[tuple(parent[0] for parent in parents) + (states[0],)] += 1
        np.add.at(transition, tuple(parent[1:] for parent in parents) + (states[:-1], states[1:]), 1)
    return smoothed_rows(initial, alpha), smoothed_rows(transition, alpha)


class FixedEmissionStructuredEM:
    """Scaled, exact smoothing over the joint bottom state (up to six PCs)."""

    def __init__(self, k_pcs, activity_parents, alpha=1.0):
        if not 1 <= k_pcs <= 6 or alpha <= 0:
            raise ValueError("Structured EM requires 1–6 PCs and positive smoothing")
        self.k, self.S, self.alpha = k_pcs, 3 ** k_pcs, alpha
        self.pa_list = [tuple(parents) for parents in activity_parents]
        if not self.pa_list or any(len(set(pa)) != len(pa) or any(j < 0 or j >= self.k for j in pa)
               for pa in self.pa_list):
            raise ValueError("Invalid activity parents")
        self.M = len(self.pa_list)
        self.pi_Z = [np.full(3, 1 / 3) for _ in range(self.k)]
        self.T_Z = [np.array([[.80, .15, .05], [.10, .80, .10], [.05, .15, .80]])
                    for _ in range(self.k)]
        self.cpt_A_init = [np.full((3,) * (len(pa) + 1), 1 / 3) for pa in self.pa_list]
        self.cpt_A_trans = [np.full((3,) * (len(pa) + 2), 1 / 3) for pa in self.pa_list]
        self.cpt_C_init = np.full((3,) * (self.M + 1), 1 / 3)
        self.cpt_C_trans = np.full((3,) * (self.M + 2), 1 / 3)
        self.ll_history, self.objective_history = [], []

    @staticmethod
    def _kron_list(arrays):
        result = arrays[0]
        for item in arrays[1:]:
            result = np.kron(result, item)
        return result

    def _compute_emission_matrix(self, likelihoods, activities):
        length = len(activities)
        emission = np.ones((length,) + (3,) * self.k)
        for index in range(self.k):
            shape = [length] + [1] * self.k
            shape[index + 1] = 3
            emission *= likelihoods[:, index].reshape(shape)

        for index, parents in enumerate(self.pa_list):
            shape = [3 if pc in parents else 1 for pc in range(self.k)]
            order = np.argsort(parents)
            first = self.cpt_A_init[index][..., activities[0, index]]
            emission[0] *= first.transpose(order).reshape(shape)
            table = self.cpt_A_trans[index].reshape(-1, 3, 3)
            observed = table[:, activities[:-1, index], activities[1:, index]]
            axes = [*order, len(parents)]
            observed = observed.reshape((3,) * len(parents) + (length - 1,)).transpose(axes)
            emission[1:] *= observed.reshape([*shape, length - 1]).transpose(
                [self.k, *range(self.k)]
            )
        return emission.reshape(length, self.S)

    def _forward_backward(self, prior, transition, emission, xi_workspace=None):
        length = len(emission)
        forward = np.empty_like(emission)
        backward = np.empty_like(emission)
        scales = np.empty(length)
        forward[0] = prior * emission[0]
        for t in range(length):
            if t:
                forward[t] = (forward[t - 1] @ transition) * emission[t]
            scales[t] = forward[t].sum()
            if scales[t] <= 0 or not np.isfinite(scales[t]):
                raise FloatingPointError(f"Impossible or invalid training evidence at step {t}")
            forward[t] /= scales[t]
        backward[-1] = 1
        for t in range(length - 2, -1, -1):
            backward[t] = transition @ (emission[t + 1] * backward[t + 1]) / scales[t + 1]

        # Reuse the single-trajectory buffers for the Xi right factor and gamma.
        if xi_workspace is None:
            xi_workspace = np.empty_like(transition)
        emission[1:] *= backward[1:]
        emission[1:] /= scales[1:, None]
        np.matmul(forward[:-1].T, emission[1:], out=xi_workspace)
        xi_workspace *= transition
        backward *= forward
        return backward, xi_workspace, float(np.log(scales).sum())

    def fit(self, lam_trajs, A_trajs, C_trajs=None, max_iter=50, tol=1e-4):
        if not len(lam_trajs) or len(lam_trajs) != len(A_trajs) or max_iter < 1 or tol <= 0:
            raise ValueError("Invalid EM training data or stopping parameters")
        for lam, A in zip(lam_trajs, A_trajs):
            if not len(A) or A.shape != (len(lam), self.M) or lam.shape != (len(A), self.k, 3):
                raise ValueError("Invalid EM trajectory shape")
            if np.any(A < 0) or np.any(A > 2) or not np.issubdtype(A.dtype, np.integer):
                raise ValueError("Activity labels must be integer states 0–2")
            if not np.isfinite(lam).all() or np.any(lam < 0) or np.any(lam.sum(-1) <= 0):
                raise ValueError("Invalid fixed emission likelihoods")

        capability_ll = 0.0
        if C_trajs is not None:
            if len(C_trajs) != len(A_trajs) or any(
                c.shape != (len(a),) or not np.issubdtype(c.dtype, np.integer)
                or np.any(c < 0) or np.any(c > 2) for a, c in zip(A_trajs, C_trajs)
            ):
                raise ValueError("Invalid capability labels")
            training = [{"A": a, "C": c} for a, c in zip(A_trajs, C_trajs)]
            self.cpt_C_init, self.cpt_C_trans = state_counts(
                training, ("C", None), [("A", j) for j in range(self.M)], self.alpha
            )
            for a, c in zip(A_trajs, C_trajs):
                capability_ll += np.log(self.cpt_C_init[tuple(a[0]) + (c[0],)])
                capability_ll += np.log(self.cpt_C_trans[tuple(a[1:].T) + (c[:-1], c[1:])]).sum()

        self.ll_history.clear()
        self.objective_history.clear()
        xi_workspace = np.empty((self.S, self.S))
        xi_sum = np.empty_like(xi_workspace)
        for iteration in range(max_iter + 1):
            prior, transition = self._kron_list(self.pi_Z), self._kron_list(self.T_Z)
            initial_sum = np.zeros(self.S)
            xi_sum.fill(0)
            initial_a = [np.zeros_like(cpt) for cpt in self.cpt_A_init]
            transition_a = [np.zeros_like(cpt) for cpt in self.cpt_A_trans]
            log_likelihood = capability_ll
            for lam, activity in zip(lam_trajs, A_trajs):
                emission = self._compute_emission_matrix(lam, activity)
                gamma, xi, ll = self._forward_backward(prior, transition, emission, xi_workspace)
                log_likelihood += ll
                initial_sum += gamma[0]
                xi_sum += xi
                joint = gamma.reshape((len(activity),) + (3,) * self.k)
                for row, parents in enumerate(self.pa_list):
                    axes = tuple(index + 1 for index in range(self.k) if index not in parents)
                    marginal = joint.sum(axis=axes).transpose(
                        [0, *(sorted(parents).index(index) + 1 for index in parents)]
                    )
                    initial_a[row][..., activity[0, row]] += marginal[0]
                    pairs = 3 * activity[:-1, row] + activity[1:, row]
                    by_pair = marginal[1:].reshape(len(pairs), 3 ** len(parents)).T @ (pairs[:, None] == np.arange(9))
                    transition_a[row] += by_pair.reshape(transition_a[row].shape)
                del emission, gamma, joint, marginal

            parameters = [*self.pi_Z, *self.T_Z, *self.cpt_A_init, *self.cpt_A_trans,
                          self.cpt_C_init, self.cpt_C_trans]
            objective = log_likelihood + self.alpha * sum(np.log(table).sum() for table in parameters)
            self.ll_history.append(float(log_likelihood))
            self.objective_history.append(float(objective))
            relative_change = (abs(objective - self.objective_history[-2]) / max(1, abs(self.objective_history[-2]))
                               if iteration else np.inf)
            previous_ll = self.ll_history[-2] if iteration else 0.0
            relative_ll = abs(log_likelihood - previous_ll) / max(1, abs(previous_ll)) if iteration else np.inf
            if iteration == max_iter or (relative_change < tol and relative_ll < tol):
                break

            roots = initial_sum.reshape((3,) * self.k)
            transitions = xi_sum.reshape((3,) * (2 * self.k))
            for j in range(self.k):
                axes_initial = tuple(axis for axis in range(self.k) if axis != j)
                axes_transition = tuple(axis for axis in range(2 * self.k) if axis not in (j, self.k + j))
                self.pi_Z[j] = smoothed_rows(roots.sum(axis=axes_initial), self.alpha)
                self.T_Z[j] = smoothed_rows(transitions.sum(axis=axes_transition), self.alpha)
            self.cpt_A_init = [smoothed_rows(counts, self.alpha) for counts in initial_a]
            self.cpt_A_trans = [smoothed_rows(counts, self.alpha) for counts in transition_a]
            del transition
        return self
