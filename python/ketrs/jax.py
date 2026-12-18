"""JAX integration for ketrs via ``jax.custom_vjp`` and ``jax.pure_callback``.

Works with ``jax.grad``, ``jax.value_and_grad``, ``jax.jacrev``, ``jax.jit``,
``jax.vmap``, and Optax optimizers across any ketrs backend state
(``Statevector``, ``GpuStatevector``, ``MPS``, or mixed-dimension
``Statevector(dims)``).

Install the optional dependency with ``pip install "ketrs[jax]"``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ketrs import Circuit, _ketrs
from ketrs._autodiff import (
    _default_state,
    _eval_expectation_and_grad,
    _eval_expectation_only,
    _observable_shape,
    _validate_param_shape,
)

__all__ = ["expectation"]


def _is_jit_tracing(x: Any) -> bool:
    """Return True if ``x`` is (or wraps) a JAX staging/JIT tracer."""
    seen: set[int] = set()
    cur = x
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if "Jaxpr" in type(cur).__name__:
            return True
        if hasattr(cur, "val"):
            cur = cur.val
        elif hasattr(cur, "primal"):
            cur = cur.primal
        else:
            break
    return False


def expectation(
    circuit: Circuit, observable: Any, state: Any = None
) -> Callable[[Any], Any]:
    """Return a JAX-differentiable callable ``f(params)`` computing
    ``⟨ψ(params)|H|ψ(params)⟩`` on ``state`` (default: ``Statevector``).

    Automatically handles single or multiple observables and single or batched
    parameter arrays (including under ``jax.vmap`` and ``jax.jit``):

    - Single ``observable`` + ``(*batch, p)`` params → shape ``(*batch,)``.
    - Sequence of ``m`` observables + ``(*batch, p)`` params → shape ``(*batch, m)``.

    Dispatches batches and multi-observable queries through ketrs's unified
    parallel adjoint / parameter-shift ``expectation_gradient`` during
    differentiation, and skips gradient computation on primal-only calls.

    Supports first-order differentiation only; higher-order differentiation
    raises ``NotImplementedError``. ``GpuStatevector`` is supported in eager
    JAX mode (not inside ``jax.jit``) because Vulkan GPU state is bound to
    its creating thread.
    """
    import jax
    import jax.numpy as jnp

    backend = _default_state(circuit, state, copy=True)
    n_params = circuit.n_parameters
    obs_count = _ketrs._observable_count(observable)
    is_multi = obs_count is not None
    obs_arg = observable
    obs_shape = _observable_shape(obs_count)

    # Validate circuit, state, and observable compatibility upfront (including
    # for empty-batch primal calls).
    backend.expectation_gradient(
        circuit, np.empty((0, n_params), dtype=np.float64), obs_arg
    )

    gpu_cls = getattr(_ketrs, "GpuStatevector", None)
    is_gpu = gpu_cls is not None and isinstance(backend, gpu_cls)

    def _eval_val_only(p_np: np.ndarray) -> np.ndarray:
        arr = np.asarray(p_np)
        return _eval_expectation_only(
            backend, circuit, arr, obs_arg, obs_shape, out_dtype=arr.dtype
        )

    def _eval_val_and_grad(p_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(p_np)
        return _eval_expectation_and_grad(
            backend, circuit, arr, obs_arg, obs_shape, out_dtype=arr.dtype
        )

    def _normalize_params(params: Any) -> Any:
        params = jnp.asarray(params)
        if jnp.issubdtype(params.dtype, jnp.complexfloating):
            raise TypeError(
                f"circuit parameters must be real-valued, got dtype {params.dtype}"
            )
        if not jnp.issubdtype(params.dtype, jnp.floating):
            params = params.astype(jnp.result_type(params, 0.0))
        _validate_param_shape(tuple(params.shape), n_params, kind="array")
        return params

    def _check_gpu_jit(params: Any) -> None:
        if is_gpu and _is_jit_tracing(params):
            raise TypeError(
                "GpuStatevector cannot be used inside jax.jit because Vulkan GPU state "
                "is bound to its creating thread; use eager JAX (without jax.jit) or a "
                "CPU Statevector/MPS."
            )

    @jax.custom_jvp
    def _eval_val_and_grad_prim(params: Any) -> tuple[Any, Any]:
        _check_gpu_jit(params)
        leading = params.shape[:-1]
        val_spec = jax.ShapeDtypeStruct(leading + obs_shape, params.dtype)
        grad_spec = jax.ShapeDtypeStruct(
            leading + obs_shape + (n_params,), params.dtype
        )
        return jax.pure_callback(
            _eval_val_and_grad,
            (val_spec, grad_spec),
            params,
            vmap_method="expand_dims",
        )

    @_eval_val_and_grad_prim.defjvp
    def _no_second_order_jvp(_primals: Any, _tangents: Any) -> Any:
        raise NotImplementedError(
            "ketrs.jax supports first-order gradients only; "
            "higher-order differentiation is not implemented"
        )

    @jax.custom_vjp
    def _fn(params: Any) -> Any:
        _check_gpu_jit(params)
        leading = params.shape[:-1]
        val_spec = jax.ShapeDtypeStruct(leading + obs_shape, params.dtype)
        return jax.pure_callback(
            _eval_val_only,
            val_spec,
            params,
            vmap_method="expand_dims",
        )

    def _fwd(params: Any) -> tuple[Any, Any]:
        val, grad = _eval_val_and_grad_prim(params)
        return val, grad

    def _bwd(grad: Any, cotangent: Any) -> tuple[Any]:
        cotangent = jnp.asarray(cotangent, dtype=grad.dtype)
        if is_multi:
            return (jnp.sum(cotangent[..., None] * grad, axis=-2),)
        return (cotangent[..., None] * grad,)

    _fn.defvjp(_fwd, _bwd)

    def _wrapped(params: Any) -> Any:
        _check_gpu_jit(params)
        return _fn(_normalize_params(params))

    return _wrapped
