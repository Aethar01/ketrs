"""Shared helpers for ketrs autodiff integrations (``ketrs.jax``, ``ketrs.torch``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ketrs import Circuit, Statevector


def _default_state(circuit: Circuit, state: Any, *, copy: bool = False) -> Any:
    """Return ``state`` (optionally copied) or a fresh zero-initialized ``Statevector``."""
    if state is not None:
        return state.copy() if copy else state
    dims = list(circuit.dims)
    if all(d == 2 for d in dims):
        return Statevector(len(dims))
    return Statevector(dims)


def _forward_only(
    backend: Any, circuit: Circuit, params: list[float], observable: Any
) -> Any:
    """Evaluate expectation value on a copy of ``backend`` without gradients."""
    st = backend.copy()
    st.run(circuit.bind(params))
    return st.expectation(observable)


def _observable_shape(obs_count: int | None) -> tuple[int, ...]:
    """Return ``(m,)`` for multi-observable queries or ``()`` for a single observable."""
    return (obs_count,) if obs_count is not None else ()


def _validate_param_shape(
    shape: tuple[int, ...], n_params: int, *, kind: str = "array"
) -> tuple[int, ...]:
    """Validate trailing parameter dimension and return the leading batch shape."""
    if len(shape) < 1 or shape[-1] != n_params:
        raise ValueError(
            f"expected parameter {kind} with trailing dim {n_params}, got shape {shape}"
        )
    return shape[:-1]


def _flatten_batch(
    arr64: np.ndarray, n_params: int
) -> tuple[tuple[int, ...], int, np.ndarray]:
    """Flatten leading batch axes of a >=2-D float64 array to ``(flat_batch, n_params)``."""
    leading = arr64.shape[:-1]
    flat_batch = int(np.prod(leading)) if leading else 1
    return leading, flat_batch, arr64.reshape((flat_batch, n_params))


def _eval_expectation_only(
    backend: Any,
    circuit: Circuit,
    params_np: np.ndarray,
    observable: Any,
    obs_shape: tuple[int, ...],
    *,
    out_dtype: Any = np.float64,
    validate_empty: bool = False,
) -> np.ndarray:
    """Evaluate expectation values over 1-D or ``(*batch, p)`` parameters without gradients."""
    arr64 = np.asarray(params_np, dtype=np.float64)
    n_params = circuit.n_parameters
    if arr64.ndim == 1:
        val = _forward_only(backend, circuit, arr64.tolist(), observable)
        return np.asarray(val, dtype=out_dtype).reshape(obs_shape)
    leading, flat_batch, flat = _flatten_batch(arr64, n_params)
    if flat_batch == 0:
        if validate_empty:
            backend.expectation_gradient(circuit, flat, observable)
        return np.empty(leading + obs_shape, dtype=out_dtype)
    vals = [_forward_only(backend, circuit, row.tolist(), observable) for row in flat]
    return np.asarray(vals, dtype=out_dtype).reshape(leading + obs_shape)


def _eval_expectation_and_grad(
    backend: Any,
    circuit: Circuit,
    params_np: np.ndarray,
    observable: Any,
    obs_shape: tuple[int, ...],
    *,
    out_dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate expectation values and gradients over 1-D or ``(*batch, p)`` parameters."""
    arr64 = np.asarray(params_np, dtype=np.float64)
    n_params = circuit.n_parameters
    if arr64.ndim == 1:
        val, grad = backend.expectation_gradient(circuit, arr64, observable)
        return (
            np.asarray(val, dtype=out_dtype).reshape(obs_shape),
            np.asarray(grad, dtype=out_dtype).reshape(obs_shape + (n_params,)),
        )
    leading, _flat_batch, flat = _flatten_batch(arr64, n_params)
    vals, grads = backend.expectation_gradient(circuit, flat, observable)
    return (
        np.asarray(vals, dtype=out_dtype).reshape(leading + obs_shape),
        np.asarray(grads, dtype=out_dtype).reshape(leading + obs_shape + (n_params,)),
    )
