import numpy as np
from scipy.special import softmax
from scipy.stats import norm
from sklearn.mixture import GaussianMixture


class PureLikelihoodGMM:
    def __init__(self, *, reg_covar=0.01, max_per_state=6000, seed=0):
        if reg_covar <= 0 or max_per_state < 2:
            raise ValueError("Invalid Gaussian emission settings")
        self.reg_covar, self.max_per_state, self.seed = reg_covar, max_per_state, seed

    def fit(self, Z_train, regime_labels):
        z = np.asarray(Z_train, dtype=float).ravel()
        labels = np.asarray(regime_labels).ravel()
        if labels.shape != z.shape or not np.isfinite(z).all():
            raise ValueError("Scores and regime labels must have matching finite observations")
        samples = [z[labels == state] for state in range(3)]
        count = min(self.max_per_state, *(len(group) for group in samples))
        if count < 2:
            raise ValueError("At least two observations from each training regime are required")
        rng = np.random.default_rng(self.seed)
        balanced = np.stack([rng.choice(group, count, replace=False) for group in samples])
        gmm = GaussianMixture(
            n_components=3, covariance_type="diag", reg_covar=self.reg_covar,
            means_init=np.median(balanced, axis=1)[:, None], random_state=self.seed, max_iter=200,
        ).fit(balanced.reshape(-1, 1))
        means, variances, weights = gmm.means_[:, 0], gmm.covariances_[:, 0], gmm.weights_
        self.converged_ = bool(gmm.converged_)
        order = np.argsort(means)[::-1]
        self.means_, self.variances_, self.weights_ = means[order], variances[order], weights[order]
        if np.any(np.diff(self.means_) >= 0):
            raise ValueError("Gaussian emission states must have distinct aligned means")
        return self

    def compute_pure_likelihood(self, z):
        # logpdf and softmax evaluate the normalized pdf even when all raw pdfs underflow.
        return softmax(norm.logpdf(np.asarray(z)[..., None], self.means_, np.sqrt(self.variances_)), axis=-1)

    def compute_optimal_hard_thresholds(self):
        thresholds = []
        for high, low in ((0, 1), (1, 2)):
            hi, lo = self.means_[[high, low]]
            vh, vl = self.variances_[[high, low]]
            difference = hi - lo
            # Center the equation at the lower mean for numerical conditioning.
            coefficients = [1 / vl - 1 / vh, 2 * difference / vh,
                            -difference ** 2 / vh + np.log(vl / vh)]
            roots = np.roots(coefficients)
            between = [float(root.real + lo) for root in roots
                       if abs(root.imag) < 1e-10 and 0 < root.real < difference]
            if len(between) != 1:
                raise ValueError("Adjacent Gaussian densities have no unique crossing between their means")
            thresholds.append(between[0])
        return np.asarray(thresholds)
