from src.models.pca_dbn_hard import ObservedDBN


class RawDBNFull(ObservedDBN):
    state_key = "raw_states"

    def check_inference_limits(self):
        if not hasattr(self, "profile_"):
            self.profile_ = self.inference_profile()
        # Hard observations are conditioned before elimination in both supported engines.
        # The unconditioned moral-graph estimate is reported alongside the actual working bound.
        m = len(self.parents)
        conditioned_clique = 3 ** (m + 2)
        joint = self.profile_["conditioned_interface_states"]
        memory = (4 * joint + conditioned_clique) * 8
        if conditioned_clique > self.settings["max_clique_states"] or memory > self.settings["max_memory_mb"] * 1e6:
            raise MemoryError(f"Conditioned 2TBN estimate: {conditioned_clique} factor states and {memory} bytes")
