from abc import ABC, abstractmethod

import numpy as np

from src.models.filtering import LOGGER, exact_joint_filter, likelihood_weighting, moral_clique_estimate
from src.preprocessing.pipeline import require_training


class BaseResilienceDBN(ABC):
    state_key = None

    def __init__(self, pipeline, config):
        self.pipeline = pipeline
        self.settings = config["dbn"]
        self.seed = config["seed"]

    def _training(self, train_data):
        if require_training(train_data) != self.pipeline.train_ids_:
            raise ValueError("Train this model with the same training trajectories as its feature pipeline")
        return [dict(**self.pipeline.transform(traj), A=traj["A_labels"], C=traj["C_labels"])
                for traj in train_data]

    @abstractmethod
    def fit(self, train_data):
        pass

    def activity_row(self, j, bottom, transition):
        return (self.a_trans if transition else self.a_init)[j][bottom]

    def _exact_filter(self, evidence, states, failed_at=None):
        backend = self.settings["backend"]
        if backend == "pyagrum":
            from src.models.pyagrum_backend import pyagrum_filter
            return pyagrum_filter(self, evidence, states, failed_at)
        if backend == "exact_tensor":
            return exact_joint_filter(self, evidence, states, failed_at)
        raise ValueError(f"Unknown filtering backend: {backend}")

    def filter_trajectory(self, test_traj):
        prepared = self.pipeline.transform(test_traj)
        evidence = prepared["likelihoods"]
        states = prepared[self.state_key] if self.state_key else None
        self.last_filter_method_ = self.settings["backend"]
        self.last_filter_warning_ = ""
        try:
            self.check_inference_limits()
            posterior, self.step_latency_ms_, _ = self._exact_filter(evidence, states)
        except (TimeoutError, MemoryError) as error:
            if states is None or self.settings["on_limit"] != "likelihood_weighting":
                raise
            LOGGER.warning("%s: %s; using sequential likelihood weighting", type(self).__name__, error)
            self.last_filter_method_ = "likelihood_weighting"
            self.last_filter_warning_ = str(error)
            posterior, self.step_latency_ms_ = likelihood_weighting(self, states)
        return posterior

    def filter_activity_trajectory(self, test_traj):
        """Exact forward filtering returning 3^M activity-layer joint posteriors."""
        prepared = self.pipeline.transform(test_traj)
        evidence = prepared["likelihoods"]
        states = prepared[self.state_key] if self.state_key else None
        self.check_inference_limits()
        _, self.step_latency_ms_, _, act_posterior = exact_joint_filter(
            self, evidence, states, return_activity=True
        )
        return act_posterior

    def check_inference_limits(self):
        pass

    def benchmark_step_latency(self, test_traj=None):
        if test_traj is not None:
            self.filter_trajectory(test_traj)
        return float(np.mean(self.step_latency_ms_))

    def count_free_parameters(self):
        tables = [*self.pi_Z, *self.T_Z, *self.a_init, *self.a_trans, self.c_init, self.c_trans]
        return sum(table.size // 3 * 2 for table in tables)

    def _resolve_masked_pcs(self, masked_subsystems):
        if masked_subsystems is None:
            return ()
        pc_indices = set()
        for item in masked_subsystems:
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if not 0 <= idx < len(self.pi_Z):
                    raise ValueError(f"Masked PC index out of range: {idx}")
                pc_indices.add(idx)
            elif isinstance(item, str):
                matched = [i for i, grp in enumerate(self.pipeline.pc_groups_) if grp == item]
                if not matched:
                    raise ValueError(f"Unknown subsystem name for masking: {item!r}")
                pc_indices.update(matched)
            else:
                raise TypeError(f"Unsupported masked subsystem selector: {type(item).__name__}")
        return tuple(sorted(pc_indices))

    def diagnose(
        self,
        trajectory,
        time,
        use_monitoring_evidence=False,
        masked_subsystems=None,
        mask_start=0,
        condition_on_failure=True,
        return_full_posterior=False,
    ):
        if self.state_key is not None:
            raise ValueError("Latent PC diagnosis uses the soft-evidence model")
        if not 0 <= time < len(trajectory["X_raw"]):
            raise ValueError("Diagnosis time is outside the trajectory")
        if not 0 <= mask_start <= time:
            raise ValueError(f"mask_start ({mask_start}) must lie in [0, time ({time})]")
        if use_monitoring_evidence:
            likelihoods = self.pipeline.transform(trajectory)["likelihoods"][:time + 1].copy()
            for pc_idx in self._resolve_masked_pcs(masked_subsystems):
                likelihoods[mask_start:time + 1, pc_idx, :] = 1.0 / 3.0
        else:
            likelihoods = np.full((time + 1, len(self.pi_Z), 3), 1.0 / 3.0)
        failed_at = time if condition_on_failure else None
        _, _, belief = self._exact_filter(likelihoods, None, failed_at=failed_at)
        marginals = np.asarray([
            belief.sum(axis=tuple(i for i in range(belief.ndim) if i != j))
            for j in range(len(self.pi_Z))
        ])
        if return_full_posterior:
            return marginals
        return marginals[:, 2]

    def inference_profile(self):
        max_clique, max_states = moral_clique_estimate(self.parents, len(self.pi_Z))
        return {"unconditioned_min_fill_clique": max_clique, "unconditioned_min_fill_states": max_states,
                "conditioned_interface_states": 3 ** (len(self.parents) + 1)
                if self.state_key else 3 ** (len(self.pi_Z) + len(self.parents) + 1)}
