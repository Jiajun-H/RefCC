"""Frozen multinomial probe solver and its explicit HVP budget protocols."""

import numpy as np
from scipy.optimize import OptimizeResult, minimize


LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
GRADIENT_LIMIT = 1e-4


class _BudgetConverged(Exception):
    def __init__(self, params, evaluations):
        self.params = params.copy()
        self.evaluations = evaluations


def fit(features, labels, classes, regularization, *, protocol="standard", optimizer=minimize):
    """Fit one candidate within the selected Newton-CG budget."""
    if protocol not in ("standard", "R", "E"):
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    hvp_limit = 50000 if protocol == "E" else 10000
    dim = features.shape[1]
    weight_size = dim * classes
    indices = np.arange(len(labels))
    cache = {}
    counts = dict(function=0, hessian_vector=0)

    def objective(params):
        weights = params[:weight_size].reshape(dim, classes)
        bias = params[weight_size:]
        logits = features @ weights + bias
        maximum = logits.max(1, keepdims=True)
        exp = np.exp(logits - maximum)
        probability = exp / exp.sum(1, keepdims=True)
        cache['params'] = params.copy()
        cache['probability'] = probability.copy()
        loss = float(np.mean(np.log(exp.sum(1)) + maximum[:, 0] - logits[indices, labels])
                     + regularization * np.square(weights).sum() / 2)
        probability[indices, labels] -= 1
        probability /= len(labels)
        gradient = np.concatenate([(features.T @ probability + regularization * weights).ravel(),
                                   probability.sum(0)])
        return loss, gradient

    def fallback_objective(params):
        counts['function'] += 1
        if counts['function'] > 10000:
            raise RuntimeError('Unified Newton-CG function budget exceeded')
        return objective(params)

    def hessian_vector(params, direction):
        counts['hessian_vector'] += 1
        calls = counts['hessian_vector']
        boundary = (protocol == "R" and calls == 10001) or (
            protocol == "E" and calls > 1 and calls % 10000 == 1)
        if boundary:
            boundary_loss, boundary_gradient = objective(params)
            if (np.isfinite(params).all() and np.isfinite(boundary_loss)
                    and np.linalg.norm(boundary_gradient) <= GRADIENT_LIMIT
                    and boundary_loss <= np.log(classes) + 1e-10):
                raise _BudgetConverged(params, counts['function'])
            if protocol == "R":
                raise RuntimeError('Unified Newton-CG HVP budget exceeded; current iterate fails original acceptance rule')
        if calls > hvp_limit:
            message = 'Extended HVP50000 budget exceeded' if protocol == "E" else 'Unified Newton-CG HVP budget exceeded'
            raise RuntimeError(message)
        if 'params' not in cache or not np.array_equal(params, cache['params']):
            objective(params)
        weights = direction[:weight_size].reshape(dim, classes)
        bias = direction[weight_size:]
        delta = features @ weights + bias
        probability = cache['probability']
        adjustment = probability * (delta - (probability * delta).sum(1, keepdims=True)) / len(labels)
        return np.concatenate([(features.T @ adjustment + regularization * weights).ravel(),
                               adjustment.sum(0)])

    result = optimizer(objective, np.zeros((dim + 1) * classes), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=5000, maxfun=10000, gtol=1e-8, ftol=1e-15,
                                   maxls=100, maxcor=100))
    loss, gradient = objective(result.x)
    norm = float(np.linalg.norm(gradient))
    stage1 = dict(iterations=int(result.nit), evaluations=int(result.nfev),
                  gradient_norm=norm, termination=str(result.message))
    fallback = None
    if norm > GRADIENT_LIMIT or not np.isfinite(result.x).all():
        try:
            result = optimizer(fallback_objective, result.x, jac=True, hessp=hessian_vector,
                               method='Newton-CG', options=dict(maxiter=5000, xtol=1e-12))
        except _BudgetConverged as stop:
            message = ("Original gradient criterion met at extended budget checkpoint"
                       if protocol == "E"
                       else "HVP budget reached; accepted current outer iterate by unchanged gradient/finite/objective rule")
            result = OptimizeResult(x=stop.params, nit=0, nfev=stop.evaluations, message=message)
        loss, gradient = objective(result.x)
        norm = float(np.linalg.norm(gradient))
        fallback = dict(method='Newton-CG exact analytic HVP', iterations=int(result.nit),
                        evaluations=int(result.nfev), counts=counts, termination=str(result.message))

    converged = bool(np.isfinite(result.x).all() and np.isfinite(loss)
                     and norm <= GRADIENT_LIMIT and loss <= np.log(classes) + 1e-10)
    diagnostics = dict(regularization=regularization, gradient_norm=norm, objective=loss,
                       objective_decrease=float(np.log(classes) - loss), converged=converged,
                       stage1=stage1, fallback=fallback)
    return result.x[:weight_size].reshape(dim, classes).copy(), result.x[weight_size:].copy(), diagnostics
