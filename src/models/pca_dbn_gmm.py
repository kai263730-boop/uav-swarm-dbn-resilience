import numpy as np
from threadpoolctl import threadpool_limits

from src.models.base_dbn import BaseResilienceDBN
from src.models.em_learner import FixedEmissionStructuredEM
from src.models.hybrid_clg_readout import SwitchingCLGReadout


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
        self.clg_readout_ = None
        return self

    def extract_pc_scores(self, record):
        proj = self.pipeline.pca.transform(record["X_raw"])
        return np.column_stack([proj[g["id"]] for g in self.pipeline.pca.groups])

    def fit_clg_readout(self, train_data, ridge=50.0):
        tr_pcs = [self.extract_pc_scores(rec) for rec in train_data]
        tr_post = [self.filter_activity_trajectory({"X_raw": rec["X_raw"]}) for rec in train_data]
        tr_f = [rec["F_true"] for rec in train_data]
        self.clg_readout_ = SwitchingCLGReadout(ridge=ridge).fit(tr_pcs, tr_post, tr_f, train_data=train_data)
        return self

    def predict_clg_curve(self, record):
        act_post = self.filter_activity_trajectory(record)
        scores = self.extract_pc_scores(record)
        return self.clg_readout_.predict(scores, act_post)

    def count_free_parameters(self):
        base = super().count_free_parameters()
        if getattr(self, "clg_readout_", None) is not None:
            return base + self.clg_readout_.count_free_parameters()
        return base
