"""L-BFGS on the posterior mode, preconditioned by the prior, with a Laplace approximation of the posterior."""

import numpy as np

from pipt.ensembles.adjoint_weights import stack_vjps
from pipt.update_schemes.core import StepReport
from pipt.update_schemes.laplace_prior import apply_cov, apply_precision
from pipt.update_schemes.lowrank_gn import LowRankGN

__all__ = ["LBFGSLaplace"]


def lbfgs_direction(gradient, pairs, cov):
    """−H g for the L-BFGS inverse Hessian H that starts from the prior covariance, applied by ``cov``."""
    q = gradient.copy()
    coefficients = []
    for s, y, rho in reversed(pairs):
        coefficients.append(rho * (s @ q))
        q -= coefficients[-1] * y
    r = cov(q)
    for (s, y, rho), a in zip(pairs, reversed(coefficients)):
        r += s * (a - rho * (y @ r))
    return -r


def lbfgs_perturbations(prior_draws, pairs, noise):
    """Draws of N(0, H) from centred prior draws, ``(n, count)``, and standard-normal ``noise``, ``(pairs, count)``.

    A BFGS update is H⁺ = Vᵀ H V + ρ s sᵀ with V = I − ρ y sᵀ, so w⁺ = Vᵀ w + √ρ s ζ has covariance H⁺ when w has H.
    """
    w = prior_draws.copy()
    for (s, y, rho), z in zip(pairs, noise):
        w += np.outer(s, np.sqrt(rho) * z - rho * (y @ w))
    return w


class LBFGSLaplace(LowRankGN):
    r"""The quasi-Newton counterpart of :class:`LowRankGN`: one gradient an iteration, and no Jacobian.

    The objective, the prior, the limits and the centre are those of
    ``lowrankgn``; what differs is where the curvature comes from. Each
    iteration takes the gradient of the objective at the centre, at one
    backward sweep, and the last ``memory`` pairs of a step and the change of
    the gradient over it define the L-BFGS inverse Hessian H. H starts from
    the prior covariance B, which is the exact inverse Hessian in every
    direction the data do not inform, and is not rescaled.

    The step is :math:`-\alpha H g`. It starts at :math:`\alpha = 1` and is
    shortened, by safeguarded quadratic interpolation, until the objective
    has fallen by the share ``armijo`` of what the gradient predicts; each
    attempt is one simulation, of the trial centre. A pair that would make H
    indefinite is left out.

    The samples are draws of N(centre, H): a draw of the prior taken through
    the stored updates. H holds the curvature of the directions the
    iterations went in only, so the samples keep the prior spread elsewhere.

    The prior ensemble is not used; ``ne = 1`` avoids simulating one.

    Notes
    -----
    Configured through the ``iteration`` block of ``keys_da``: ``max_iter``,
    ``max_inner_iter`` (attempts of one line search) and ``data_misfit_tol``
    as for ``lowrankgn``, and

    ``memory``
        Number of pairs kept (default 10).
    ``armijo``
        Share of the predicted decrease a step must achieve (default 1e-4).
    """

    RESTART_ATTRIBUTES = (*LowRankGN.RESTART_ATTRIBUTES, "pairs")

    def __init__(self, keys_da, keys_en, sim, ensemble=None):
        super().__init__(keys_da, keys_en, sim, ensemble)
        options = self.keys_da.get("iteration", {})
        self.memory = options.get("memory", 10)
        if type(self.memory) is not int or self.memory < 1:
            raise ValueError("memory must be a positive integer")
        self.armijo = options.get("armijo", 1e-4)
        self.pairs = []  # (s, y, 1 / sᵀy) of the steps remembered, oldest first
        self.step_used = None

    def _linearize(self):
        """The gradient of the objective at the centre: the prior's part, and one backward sweep for the data's."""
        weights = ((self.centre_pred - self.obs_vector) / self.obs_variance)[:, None]
        centre = self.state_layout.member_dicts(self.centre)[0]
        products = self.sim.run_vjp(centre, self.data_layout.to_frame(weights))
        gradient = apply_precision(self.prior_blocks, self.centre - self.mu) + stack_vjps(products, self.idX, 1)[0]
        if not np.isfinite(gradient).all():
            raise ValueError(f"Nonfinite gradient at MAP iteration {self.iteration}.")
        return gradient

    def update_step(self) -> StepReport:
        """One quasi-Newton iteration: shorten the step from the same centre until the objective falls enough."""
        if self._linearization is None:
            self._linearization = self._linearize()
        gradient = self._linearization
        misfit = self._misfit(self.centre_pred)
        objective = self._objective(self.centre, misfit)
        self.prev_data_misfit_mean = self.data_misfit_mean
        direction = lbfgs_direction(gradient, self.pairs, lambda q: apply_cov(self.prior_blocks, q))

        centre_output = self.ensemble.member_outputs[0][0]
        valid_trial = False
        length = 1.0
        for _ in range(self.max_inner_iter):
            self.step_used = length
            x = self._bounded(self.centre + length * direction)
            step = x - self.centre
            slope = gradient @ step  # along the step as the limits leave it
            if not slope < 0:
                self._converged = True
                self.conv_msg = "Stationary at the feasible centre"
                break
            forecast, trial_misfit, trial_objective = self._try(x)
            valid_trial |= bool(np.isfinite(trial_misfit))
            if trial_objective <= objective + self.armijo * slope:
                report = self._accept(x, forecast, misfit, trial_misfit)
                self._linearization = self._linearize()
                change = self._linearization - gradient
                if step @ change > 1e-10 * np.sqrt((step @ step) * (change @ change)):
                    self.pairs = [*self.pairs, (step, change, 1 / (step @ change))][-self.memory:]
                return report
            shorter = 0.5 * length
            if np.isfinite(trial_objective):  # the minimum of the parabola through both values and the slope
                shorter = -slope * length / (2 * (trial_objective - objective - slope))
            length = float(np.clip(shorter, 0.1 * length, 0.5 * length))
        else:
            return self._give_up(valid_trial, centre_output)
        return StepReport(accepted=False, state=self.enX, misfit=self.ensemble_misfit)

    def log_columns(self, prior_run: bool = False) -> dict:
        return {"step": "" if prior_run else self.step_used, "pairs": "" if prior_run else len(self.pairs)}

    def _posterior_perturbations(self, draws):
        return lbfgs_perturbations(draws, self.pairs, self.ensemble.rng.randn(len(self.pairs), draws.shape[1]))
