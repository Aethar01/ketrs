"""JAX integration for ketrs via ``jax.custom_vjp`` and ``jax.pure_callback``.

Works with ``jax.grad``, ``jax.value_and_grad``, ``jax.jacrev``, ``jax.jit``,
``jax.vmap``, and Optax optimizers across any ketrs backend state
(``Statevector``, ``GpuStatevector``, ``MPS``, or mixed-dimension
``Statevector(dims)``).

Install the optional dependency with ``pip install "ketrs[jax]"``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ketrs import Circuit, Statevector, _ketrs

__all__ = ["expectation"]


def _default_state(circuit: Circuit, state: Any) -> Any:
    if state is not None:
        return state
    dims = list(circuit.dims)
    if all(d == 2 for d in dims):
        return Statevector(len(dims))
    return Statevector(dims)


def _forward_only(backend: Any, circuit: Circuit, params: list[float], observable: Any) -> Any:
    st = backend.copy()
    st.run(circuit.bind(params))
    return st.expectation(observable)


def expectation(circuit: Circuit, observable: Any, state: Any = None):
    """Return a JAX-differentiable callable ``f(params)`` computing
    ``⟨ψ(params)|H|ψ(params)⟩`` on ``state`` (default: ``Statevector``).

    Automatically handles single or multiple observables and single or batched
    parameter arrays (including under ``jax.vmap`` and ``jax.jit``):

    - Single ``observable`` + ``(*batch, p)`` params → shape ``(*batch,)``.
    - Sequence of ``m`` observables + ``(*batch, p)`` params → shape ``(*batch, m)``.

    Dispatches batches and multi-observable queries through ketrs's unified
    parallel adjoint / parameter-shift ``expectation_gradient`` during
    differentiation, and skips gradient computation on primal-only calls.
    """
    import jax
    import jax.numpy as jnp

    backend = _default_state(circuit, state)
    n_params = circuit.n_parameters
    obs_count = _ketrs._observable_count(observable)
    is_multi = obs_count is not None
    obs_arg = observable
    obs_shape = (obs_count,) if is_multi else ()

    def _eval_val_only(p_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(p_np)
        out_dtype = arr.dtype
        arr64 = arr.astype(np.float64, copy=False)
        if arr64.ndim == 1:
            val = _forward_only(backend, circuit, arr64.tolist(), obs_arg)
            return np.asarray(val, dtype=out_dtype).reshape(obs_shape)
        leading = arr64.shape[:-1]
        flat_batch = int(np.prod(leading)) if leading else 1
        flat = arr64.reshape((flat_batch, n_params))
        if flat_batch == 0:
            return np.empty(leading + obs_shape, dtype=out_dtype)
        vals = [
            _forward_only(backend, circuit, row.tolist(), obs_arg)
            for row in flat
        ]
        return np.asarray(vals, dtype=out_dtype).reshape(leading + obs_shape)

    def _eval_val_and_grad(p_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(p_np)
        out_dtype = arr.dtype
        arr64 = arr.astype(np.float64, copy=False)
        if arr64.ndim == 1:
            val, grad = backend.expectation_gradient(circuit, arr64, obs_arg)
            return (
                np.asarray(val, dtype=out_dtype).reshape(obs_shape),
                np.asarray(grad, dtype=out_dtype).reshape(obs_shape + (n_params,)),
            )
        leading = arr64.shape[:-1]
        flat_batch = int(np.prod(leading)) if leading else 1
        flat = arr64.reshape((flat_batch, n_params))
        vals, grads = backend.expectation_gradient(circuit, flat, obs_arg)
        return (
            np.asarray(vals, dtype=out_dtype).reshape(leading + obs_shape),
            np.asarray(grads, dtype=out_dtype).reshape(leading + obs_shape + (n_params,)),
        )

    def _normalize_params(params):
        params = jnp.asarray(params)
        if jnp.issubdtype(params.dtype, jnp.complexfloating):
            raise TypeError(f"circuit parameters must be real-valued, got dtype {params.dtype}")
        if not jnp.issubdtype(params.dtype, jnp.floating):
            params = params.astype(jnp.result_type(params, 0.0))
        if params.ndim < 1 or params.shape[-1] != n_params:
            raise ValueError(
                f"expected parameter array with trailing dim {n_params}, got shape {params.shape}"
            )
        return params

    @jax.custom_vjp
    def _fn(params):
        leading = params.shape[:-1]
        val_spec = jax.ShapeDtypeStruct(leading + obs_shape, params.dtype)
        return jax.pure_callback(
            _eval_val_only,
            val_spec,
            params,
            vmap_method="expand_dims",
        )

    def _fwd(params):
        leading = params.shape[:-1]
        val_spec = jax.ShapeDtypeStruct(leading + obs_shape, params.dtype)
        grad_spec = jax.ShapeDtypeStruct(leading + obs_shape + (n_params,), params.dtype)
        val, grad = jax.pure_callback(
            _eval_val_and_grad,
            (val_spec, grad_spec),
            params,
            vmap_method="expand_dims",
        )
        return val, grad

    def _bwd(grad, cotangent):
        cotangent = jnp.asarray(cotangent, dtype=grad.dtype)
        if is_multi:
            return (jnp.sum(cotangent[..., None] * grad, axis=-2),)
        return (cotangent[..., None] * grad,)

    _fn.defvjp(_fwd, _bwd)

    def _wrapped(params):
        return _fn(_normalize_params(params))

    return _wrapped
