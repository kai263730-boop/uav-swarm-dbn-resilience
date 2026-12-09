from src.models.base_dbn import BaseResilienceDBN
from src.models.em_learner import state_counts


class ObservedDBN(BaseResilienceDBN):
    def fit(self, train_data):
        training = self._training(train_data)
        self.parents = self.pipeline.parents(raw=self.state_key == "raw_states")
        columns = training[0][self.state_key].shape[1]
        alpha = self.settings["alpha"]
        pairs = [state_counts(training, (self.state_key, j), [], alpha) for j in range(columns)]
        self.pi_Z, self.T_Z = map(list, zip(*pairs))
        for item in training:
            item["Z"] = item[self.state_key]
        self.fit_upper(training)
        return self

    def fit_upper(self, training):
        alpha = self.settings["alpha"]
        activities = [state_counts(training, ("A", j), [("Z", parent) for parent in parents], alpha)
                      for j, parents in enumerate(self.parents)]
        self.a_init, self.a_trans = map(list, zip(*activities))
        self.c_init, self.c_trans = state_counts(training, ("C", None),
                                                [("A", j) for j in range(len(self.parents))], alpha)


class PCADBNHard(ObservedDBN):
    state_key = "pc_states"
