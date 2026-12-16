"""PyTorch autograd integration for ketrs.

Wraps ketrs's exact adjoint / parameter-shift differentiation inside
``torch.autograd.Function``, working across any ketrs backend state
(``Statevector``, ``GpuStatevector``, ``MPS``, or mixed-dimension
``Statevector(dims)``).

Install the optional dependency with ``pip install "ketrs[torch]"``.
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


_EXPECTATION_FN_CLS = None
_EXPECTATIONS_FN_CLS = None


def _get_expectation_fn():
    global _EXPECTATION_FN_CLS
    if _EXPECTATION_FN_CLS is not None:
        return _EXPECTATION_FN_CLS

    import torch

    class _ExpectationFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, p, circuit, observable, backend):
            n_params = circuit.n_parameters
            p_np = p.detach().to(device="cpu", dtype=torch.float64).numpy()
            if p_np.ndim < 1 or p_np.shape[-1] != n_params:
                raise ValueError(
                    f"expected parameter tensor with trailing dim {n_params}, got shape {tuple(p.shape)}"
                )
            need_grad = ctx.needs_input_grad[0]
            if p_np.ndim == 1:
                if need_grad:
                    val, grad = backend.expectation_gradient(circuit, p_np.tolist(), observable)
                    grad_t = torch.as_tensor(
                        np.asarray(grad, dtype=np.float64), dtype=p.dtype, device=p.device
                    )
                    ctx.save_for_backward(grad_t)
                else:
                    val = _forward_only_single(backend, circuit, p_np.tolist(), observable)
                return torch.tensor(val, dtype=p.dtype, device=p.device)

            leading = p_np.shape[:-1]
            flat_batch = int(np.prod(leading)) if leading else 1
            flat = p_np.reshape((flat_batch, n_params))
            if need_grad:
                vals, grads = backend.expectation_gradient_batch(circuit, flat, observable)
                grad_t = torch.as_tensor(
                    np.asarray(grads, dtype=np.float64).reshape(leading + (n_params,)),
                    dtype=p.dtype,
                    device=p.device,
                )
                ctx.save_for_backward(grad_t)
            else:
                vals = [
                    _forward_only_single(backend, circuit, row.tolist(), observable)
                    for row in flat
                ]
            return torch.as_tensor(
                np.asarray(vals, dtype=np.float64).reshape(leading),
                dtype=p.dtype,
                device=p.device,
            )

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            (grad_t,) = ctx.saved_tensors
            return grad_output.unsqueeze(-1) * grad_t, None, None, None

    _EXPECTATION_FN_CLS = _ExpectationFn
    return _EXPECTATION_FN_CLS


def _get_expectations_fn():
    global _EXPECTATIONS_FN_CLS
    if _EXPECTATIONS_FN_CLS is not None:
        return _EXPECTATIONS_FN_CLS

    import torch

    class _ExpectationsFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, p, circuit, obs_list, backend):
            n_params = circuit.n_parameters
            p_np = p.detach().to(device="cpu", dtype=torch.float64).numpy()
            if p_np.ndim != 1 or p_np.shape[0] != n_params:
                raise ValueError(
                    f"expected 1-D parameter tensor of length {n_params}, got shape {tuple(p.shape)}"
                )
            if ctx.needs_input_grad[0]:
                vals, jac = backend.expectations_gradient(circuit, p_np.tolist(), obs_list)
                jac_t = torch.as_tensor(
                    np.asarray(jac, dtype=np.float64), dtype=p.dtype, device=p.device
                )
                ctx.save_for_backward(jac_t)
            else:
                vals = _forward_only_multi(backend, circuit, p_np.tolist(), obs_list)
            return torch.as_tensor(
                np.asarray(vals, dtype=np.float64), dtype=p.dtype, device=p.device
            )

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            (jac_t,) = ctx.saved_tensors
            return grad_output @ jac_t, None, None, None

    _EXPECTATIONS_FN_CLS = _ExpectationsFn
    return _EXPECTATIONS_FN_CLS


def expectation(circuit: Circuit, params: Any, observable: Any, state: Any = None):
    """Evaluate ``⟨ψ(params)|H|ψ(params)⟩`` with exact PyTorch autograd.

    ``params`` may be a 1-D tensor ``(p,)`` (returning a scalar tensor) or a
    batched tensor ``(*batch, p)`` (returning shape ``(*batch,)`` evaluated in
    parallel via ``expectation_gradient_batch``). Skips gradient computation
    under ``torch.no_grad()`` or when ``params.requires_grad`` is ``False``.
    """
    backend = _default_state(circuit, state)
    return _get_expectation_fn().apply(params, circuit, observable, backend)


def expectations(circuit: Circuit, params: Any, observables: list[Any], state: Any = None):
    """Evaluate ``⟨ψ(params)|Hᵢ|ψ(params)⟩`` for every observable in
    ``observables`` with exact PyTorch autograd via ``expectations_gradient``.
    """
    backend = _default_state(circuit, state)
    return _get_expectations_fn().apply(params, circuit, list(observables), backend)


__all__ = ["expectation", "expectations"]
