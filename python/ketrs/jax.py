"""JAX integration for ketrs via ``jax.custom_vjp`` and ``jax.pure_callback``.

Works with ``jax.grad``, ``jax.value_and_grad``, ``jax.jit``, ``jax.vmap``,
and Optax optimizers across any ketrs backend state (``Statevector``,
``GpuStatevector``, ``MPS``, or mixed-dimension ``Statevector(dims)``).

Install the optional dependency with ``pip install "ketrs[jax]"``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ketrs import Circuit, Statevector


def _default_state(circuit: Circuit, state: Any) -> Any:
    if state is not None:
        return state
    if circuit.is_qubit_only:
        return Statevector(circuit.n_qubits)
    return Statevector(list(circuit.dims))


def _forward_only_single(backend: Any, circuit: Circuit, params: list[float], observable: Any) -> float:
    st = backend.copy()
    st.run(circuit.bind(params))
    return float(st.expectation(observable))


def _forward_only_multi(backend: Any, circuit: Circuit, params: list[float], observables: list[Any]) -> np.ndarray:
    st = backend.copy()
    st.run(circuit.bind(params))
    return np.asarray([float(st.expectation(obs)) for obs in observables], dtype=np.float64)


def expectation(circuit: Circuit, observable: Any, state: Any = None):
    """Return a JAX-differentiable callable ``f(params) -> scalar`` computing
    ``⟨ψ(params)|H|ψ(params)⟩`` on ``state`` (default: ``Statevector``).

    Supports 1-D parameter vectors ``(p,)`` as well as batched arrays
    ``(*batch, p)`` (including under ``jax.vmap`` and ``jax.jit``), dispatching
    batches through ketrs's parallel ``expectation_gradient_batch`` during
    differentiation and avoiding gradient computation on primal-only calls.
    """
    import jax
    import jax.numpy as jnp

    backend = _default_state(circuit, state)
    n_params = circuit.n_parameters

    def _eval_val_only(p_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(p_np)
        out_dtype = arr.dtype
        arr64 = arr.astype(np.float64, copy=False)
        if arr64.ndim == 1:
            val = _forward_only_single(backend, circuit, arr64.tolist(), observable)
            return np.asarray(val, dtype=out_dtype)
        leading = arr64.shape[:-1]
        flat_batch = int(np.prod(leading)) if leading else 1
        flat = arr64.reshape((flat_batch, n_params))
        vals = [
            _forward_only_single(backend, circuit, row.tolist(), observable)
            for row in flat
        ]
        return np.asarray(vals, dtype=out_dtype).reshape(leading)

    def _eval_val_and_grad(p_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(p_np)
        out_dtype = arr.dtype
        arr64 = arr.astype(np.float64, copy=False)
        if arr64.ndim == 1:
            val, grad = backend.expectation_gradient(circuit, arr64.tolist(), observable)
            return np.asarray(val, dtype=out_dtype), np.asarray(grad, dtype=out_dtype)
        leading = arr64.shape[:-1]
        flat_batch = int(np.prod(leading)) if leading else 1
        flat = arr64.reshape((flat_batch, n_params))
        vals, grads = backend.expectation_gradient_batch(circuit, flat, observable)
        return (
            np.asarray(vals, dtype=out_dtype).reshape(leading),
            np.asarray(grads, dtype=out_dtype).reshape(leading + (n_params,)),
        )

    def _normalize_params(params):
        params = jnp.asarray(params)
        if not jnp.issubdtype(params.dtype, jnp.floating):
            params = params.astype(jnp.float32)
        if params.ndim < 1 or params.shape[-1] != n_params:
            raise ValueError(
                f"expected parameter array with trailing dim {n_params}, got shape {params.shape}"
            )
        return params

    @jax.custom_vjp
    def _fn(params):
        params = _normalize_params(params)
        leading = params.shape[:-1]
        val_spec = jax.ShapeDtypeStruct(leading, params.dtype)
        return jax.pure_callback(
            _eval_val_only,
            val_spec,
            params,
            vmap_method="expand_dims",
        )

    def _fwd(params):
        params = _normalize_params(params)
        leading = params.shape[:-1]
        val_spec = jax.ShapeDtypeStruct(leading, params.dtype)
        grad_spec = jax.ShapeDtypeStruct(leading + (n_params,), params.dtype)
        val, grad = jax.pure_callback(
            _eval_val_and_grad,
            (val_spec, grad_spec),
            params,
            vmap_method="expand_dims",
        )
        return val, grad

    def _bwd(grad, cotangent):
        cotangent = jnp.asarray(cotangent, dtype=grad.dtype)
        return (cotangent[..., None] * grad,)

    _fn.defvjp(_fwd, _bwd)
    return _fn


def expectations(circuit: Circuit, observables: list[Any], state: Any = None):
    """Return a JAX-differentiable callable ``f(params) -> array[(m,)]``
    computing ``⟨ψ(params)|Hᵢ|ψ(params)⟩`` for every observable in
    ``observables`` in a single forward + shared backward adjoint pass.
    """
    import jax
    import jax.numpy as jnp

    backend = _default_state(circuit, state)
    obs_list = list(observables)
    n_obs = len(obs_list)
    n_params = circuit.n_parameters

    def _eval_val_only(p_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(p_np)
        out_dtype = arr.dtype
        vals = _forward_only_multi(
            backend, circuit, arr.astype(np.float64, copy=False).tolist(), obs_list
        )
        return vals.astype(out_dtype, copy=False)

    def _eval_val_and_jac(p_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(p_np)
        out_dtype = arr.dtype
        vals, jac = backend.expectations_gradient(
            circuit, arr.astype(np.float64, copy=False).tolist(), obs_list
        )
        return np.asarray(vals, dtype=out_dtype), np.asarray(jac, dtype=out_dtype)

    def _normalize_params(params):
        params = jnp.asarray(params)
        if not jnp.issubdtype(params.dtype, jnp.floating):
            params = params.astype(jnp.float32)
        if params.ndim != 1 or params.shape[0] != n_params:
            raise ValueError(
                f"expected 1-D parameter vector of length {n_params}, got shape {params.shape}"
            )
        return params

    @jax.custom_vjp
    def _fn(params):
        params = _normalize_params(params)
        val_spec = jax.ShapeDtypeStruct((n_obs,), params.dtype)
        return jax.pure_callback(
            _eval_val_only,
            val_spec,
            params,
            vmap_method="sequential",
        )

    def _fwd(params):
        params = _normalize_params(params)
        val_spec = jax.ShapeDtypeStruct((n_obs,), params.dtype)
        jac_spec = jax.ShapeDtypeStruct((n_obs, n_params), params.dtype)
        vals, jac = jax.pure_callback(
            _eval_val_and_jac,
            (val_spec, jac_spec),
            params,
            vmap_method="sequential",
        )
        return vals, jac

    def _bwd(jac, cotangent):
        cotangent = jnp.asarray(cotangent, dtype=jac.dtype)
        return (cotangent @ jac,)

    _fn.defvjp(_fwd, _bwd)
    return _fn


__all__ = ["expectation", "expectations"]
