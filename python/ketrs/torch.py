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


_EXPECTATION_FN_CLS = None


def _get_expectation_fn():
    global _EXPECTATION_FN_CLS
    if _EXPECTATION_FN_CLS is not None:
        return _EXPECTATION_FN_CLS

    import torch

    class _ExpectationFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, p, circuit, observable, obs_count, backend):
            if p.is_complex():
                raise TypeError(f"circuit parameters must be real-valued, got dtype {p.dtype}")
            n_params = circuit.n_parameters
            p_np = p.detach().to(device="cpu", dtype=torch.float64).numpy()
            if p_np.ndim < 1 or p_np.shape[-1] != n_params:
                raise ValueError(
                    f"expected parameter tensor with trailing dim {n_params}, got shape {tuple(p.shape)}"
                )
            is_multi = obs_count is not None
            obs_shape = (obs_count,) if is_multi else ()
            out_dtype = p.dtype if p.is_floating_point() else torch.get_default_dtype()
            need_grad = ctx.needs_input_grad[0]
            ctx.is_multi = is_multi

            if p_np.ndim == 1:
                if need_grad:
                    val, grad = backend.expectation_gradient(circuit, p_np, observable)
                    grad_t = torch.as_tensor(
                        np.asarray(grad, dtype=np.float64).reshape(obs_shape + (n_params,)),
                        dtype=out_dtype,
                        device=p.device,
                    )
                    ctx.save_for_backward(grad_t)
                else:
                    val = _forward_only(backend, circuit, p_np.tolist(), observable)
                if not is_multi:
                    return torch.tensor(float(val), dtype=out_dtype, device=p.device)
                return torch.as_tensor(
                    np.asarray(val, dtype=np.float64).reshape(obs_shape),
                    dtype=out_dtype,
                    device=p.device,
                )

            leading = p_np.shape[:-1]
            flat_batch = int(np.prod(leading)) if leading else 1
            flat = p_np.reshape((flat_batch, n_params))
            if need_grad:
                vals, grads = backend.expectation_gradient(circuit, flat, observable)
                grad_t = torch.as_tensor(
                    np.asarray(grads, dtype=np.float64).reshape(
                        leading + obs_shape + (n_params,)
                    ),
                    dtype=out_dtype,
                    device=p.device,
                )
                ctx.save_for_backward(grad_t)
            else:
                if flat_batch == 0:
                    vals = np.empty(leading + obs_shape, dtype=np.float64)
                else:
                    vals = [
                        _forward_only(backend, circuit, row.tolist(), observable)
                        for row in flat
                    ]
            return torch.as_tensor(
                np.asarray(vals, dtype=np.float64).reshape(leading + obs_shape),
                dtype=out_dtype,
                device=p.device,
            )

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            (grad_t,) = ctx.saved_tensors
            if ctx.is_multi:
                grad_p = (grad_output.unsqueeze(-1) * grad_t).sum(dim=-2)
            else:
                grad_p = grad_output.unsqueeze(-1) * grad_t
            return grad_p, None, None, None, None

    _EXPECTATION_FN_CLS = _ExpectationFn
    return _EXPECTATION_FN_CLS


def expectation(circuit: Circuit, params: Any, observable: Any, state: Any = None):
    """Evaluate ``⟨ψ(params)|H|ψ(params)⟩`` with exact PyTorch autograd.

    Automatically handles single or multiple observables and single or batched
    parameter tensors:

    - Single ``observable`` + ``(*batch, p)`` tensor → shape ``(*batch,)``.
    - Sequence of ``m`` observables + ``(*batch, p)`` tensor → shape ``(*batch, m)``.

    Skips gradient computation under ``torch.no_grad()`` or when
    ``params.requires_grad`` is ``False``.
    """
    import torch

    backend = _default_state(circuit, state)
    obs_count = _ketrs._observable_count(observable)
    p = params if isinstance(params, torch.Tensor) else torch.as_tensor(params)
    return _get_expectation_fn().apply(p, circuit, observable, obs_count, backend)
