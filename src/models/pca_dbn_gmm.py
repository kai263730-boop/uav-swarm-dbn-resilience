from threadpoolctl import threadpool_limits

from src.models.base_dbn import BaseResilienceDBN
from src.models.em_learner import FixedEmissionStructuredEM


class PCADBNGMM(BaseResilienceDBN):
    @threadpool_limits.wrap(limits=1)
    def fit(self, train_data):
        training = self._training(train_data)
        self.parents = self.pipeline.parents()
        self.em_ = FixedEmissionStructuredEM(len(self.pipeline.gmms_), self.parents, self.settings["alpha"]).fit(
            [entry["likelihoods"] for entry in training],
            [entry["A"] for entry in training],
            [entry["C"] for entry in training],
            max_iter=self.settings["em_max_iter"], tol=self.settings["em_tol"],
        )
        self.pi_Z, self.T_Z = self.em_.pi_Z, self.em_.T_Z
        self.a_init, self.a_trans = self.em_.cpt_A_init, self.em_.cpt_A_trans
        self.c_init, self.c_trans = self.em_.cpt_C_init, self.em_.cpt_C_trans
        return self
