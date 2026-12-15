"""lbfgs against the known posterior of a linear-Gaussian problem."""

import numpy as np
import pandas as pd
import pytest

from misc.structures import PETDataFrame
from pipt import LBFGSLaplace
from pipt.update_schemes.lbfgs_laplace import lbfgs_direction, lbfgs_perturbations

NX, ND = 12, 5


class Linear:
    """`d = G x`, one datum per index, with the weighted adjoint `W^T G`."""

    def __init__(self, G):
        self.G = G
        index = list(range(G.shape[0]))
        self.input_dict = {"reporttype": "index", "reportpoint": index, "datatype": ["value"], "parallel": 1}
        self.true_order = ["index", index]
        self.datatype = ["value"]
        self.forwards, self.sweeps = 0, []

    def run_fwd_sim(self, state, member_index, *args, **kwargs):
        self.forwards += 1
        return [{"value": np.array([y])} for y in self.G @ state["x"]]

    def run_vjp(self, state, weights):
        columns = np.stack(list(weights["value"]))
        self.sweeps.append(columns.shape[1])
        return {"x": columns.T @ self.G}


def run(tmp_path, monkeypatch, samples=1, **iteration):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    G = rng.standard_normal((ND, NX))
    R = np.array([0.01, 0.1, 0.5, 1.0, 4.0])
    d = rng.standard_normal(ND)
    index = pd.Index(range(ND), name="index")
    PETDataFrame(pd.DataFrame({"value": d}, index=index)).to_pickle("data.pkl")
    PETDataFrame(pd.DataFrame({"value": [["abs", r] for r in R]}, index=index)).to_pickle("var.pkl")
    np.savez("mean.npz", x=np.linspace(-1, 1, NX))
    keys_da = {
        "scheme": "lbfgs", "analysis": "laplace", "obsname": "index", "datatype": ["value"],
        "truedataindex": list(range(ND)), "assimindex": list(range(ND)),
        "data": "data.pkl", "datavar": "var.pkl", "nosave": True, "laplace": {"posterior_samples": samples},
        "iteration": {"max_iter": 60, "data_misfit_tol": 1e-14, **iteration},
    }
    keys_en = {"ne": 1, "state": ["x"], "seed": 1, "disable_tqdm": True, "save_prior": False,
               "prior_x": {"vario": "exp", "mean": "mean.npz", "var": 2.0, "range": 3.0, "aniso": 1.0, "angle": 0.0,
                           "grid": [NX, 1, 1]}}
    sim = Linear(G)
    scheme = LBFGSLaplace(keys_da, keys_en, sim)
    result = scheme.run_assimilation()
    h = np.abs(np.arange(NX) - np.arange(NX)[:, None])
    m, C = np.linspace(-1, 1, NX), 2 * np.exp(-3 * (h / 3)**1.9)
    K = C @ G.T @ np.linalg.inv(G @ C @ G.T + np.diag(R))
    return scheme, result, sim, m + K @ (d - G @ m), C - K @ G @ C


def dense_inverse_hessian(cov, pairs):
    H = cov.copy()
    for s, y, rho in pairs:
        V = np.eye(len(s)) - rho * np.outer(y, s)
        H = V.T @ H @ V + rho * np.outer(s, s)
    return H


@pytest.fixture
def pairs_and_cov():
    rng = np.random.default_rng(3)
    root = rng.standard_normal((NX, NX))
    hessian = np.linalg.inv(root @ root.T) + (lambda a: a @ a.T)(rng.standard_normal((NX, 3)))
    steps = rng.standard_normal((4, NX))
    return [(s, hessian @ s, 1 / (s @ hessian @ s)) for s in steps], root @ root.T, root


def test_the_direction_is_minus_the_inverse_hessian_of_the_stored_updates_times_the_gradient(pairs_and_cov):
    pairs, cov, _ = pairs_and_cov
    gradient = np.random.default_rng(4).standard_normal(NX)
    np.testing.assert_allclose(lbfgs_direction(gradient, pairs, lambda q: cov @ q),
                               -dense_inverse_hessian(cov, pairs) @ gradient, rtol=1e-10)
    np.testing.assert_allclose(lbfgs_direction(gradient, [], lambda q: cov @ q), -cov @ gradient)


def test_the_perturbations_have_the_inverse_hessian_as_covariance(pairs_and_cov):
    pairs, cov, root = pairs_and_cov
    # The map is linear in (prior draw, noise): apply it to a basis of both
    from_prior = lbfgs_perturbations(root, pairs, np.zeros((len(pairs), NX)))
    from_noise = lbfgs_perturbations(np.zeros((NX, len(pairs))), pairs, np.eye(len(pairs)))
    np.testing.assert_allclose(from_prior @ from_prior.T + from_noise @ from_noise.T,
                               dense_inverse_hessian(cov, pairs), rtol=1e-9, atol=1e-12)


def test_the_centre_is_the_posterior_mean_at_one_sweep_an_iteration_and_no_prior_ensemble(tmp_path, monkeypatch):
    scheme, result, sim, mean, cov = run(tmp_path, monkeypatch)
    np.testing.assert_allclose(scheme.centre, mean, atol=1e-6 * np.sqrt(np.diag(cov)).max())
    assert set(sim.sweeps) == {1} and len(sim.sweeps) == result.nit + 1
    # The prior mean, a trial per attempt, and the one sample
    assert result.nit + 2 <= sim.forwards <= 3 * result.nit + 2


def test_the_samples_take_the_curvature_the_iterations_found(tmp_path, monkeypatch):
    count = 4000
    scheme, result, sim, mean, cov = run(tmp_path, monkeypatch, samples=count)
    predicted = sim.G @ (np.asarray(result.x) - mean[:, None])
    exact = np.diag(sim.G @ cov @ sim.G.T)
    prior = np.diag(sim.G @ (2 * np.exp(-3 * (np.abs(np.subtract.outer(np.arange(NX), np.arange(NX))) / 3)**1.9)) @ sim.G.T)
    assert (exact < 0.5 * prior).all()
    np.testing.assert_allclose(predicted.var(axis=1, ddof=1), exact, rtol=0.25)


def test_a_short_memory_still_finds_the_mode(tmp_path, monkeypatch):
    scheme, _, _, mean, cov = run(tmp_path, monkeypatch, memory=2, max_iter=200)
    assert len(scheme.pairs) == 2
    np.testing.assert_allclose(scheme.centre, mean, atol=1e-5 * np.sqrt(np.diag(cov)).max())
