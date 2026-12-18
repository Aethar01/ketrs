"""PyTorch autograd integration for ketrs.

Wraps ketrs's exact adjoint / parameter-shift differentiation inside
``torch.autograd.Function``, working across any ketrs backend state
(``Statevector``, ``GpuStatevector``, ``MPS``, or mixed-dimension
``Statevector(dims)``).

Install the optional dependency with ``pip install "ketrs[torch]"``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ketrs import Circuit, _ketrs
from ketrs._autodiff import (
    _default_state,
    _eval_expectation_and_grad,
    _eval_expectation_only,
    _observable_shape,
    _validate_param_shape,
)

if TYPE_CHECKING:
    import torch

__all__ = ["expectation"]

_EXPECTATION_FN_CLS: Any = None


def _get_expectation_fn() -> Any:
    global _EXPECTATION_FN_CLS
    if _EXPECTATION_FN_CLS is not None:
        return _EXPECTATION_FN_CLS

    import torch

    class _ExpectationFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            p: torch.Tensor,
            circuit: Circuit,
            observable: Any,
            obs_count: int | None,
            backend: Any,
        ) -> torch.Tensor:
            if p.is_complex():
                raise TypeError(
                    f"circuit parameters must be real-valued, got dtype {p.dtype}"
                )
            n_params = circuit.n_parameters
            _validate_param_shape(tuple(p.shape), n_params, kind="tensor")
            p_np = p.detach().to(device="cpu", dtype=torch.float64).numpy()
            obs_shape = _observable_shape(obs_count)
            out_dtype = p.dtype if p.is_floating_point() else torch.get_default_dtype()
            need_grad = ctx.needs_input_grad[0]
            ctx.is_multi = obs_count is not None

            if need_grad:
                val_np, grad_np = _eval_expectation_and_grad(
                    backend, circuit, p_np, observable, obs_shape
                )
                grad_t = torch.as_tensor(grad_np, dtype=out_dtype, device=p.device)
                ctx.save_for_backward(grad_t)
            else:
                val_np = _eval_expectation_only(
                    backend,
                    circuit,
                    p_np,
                    observable,
                    obs_shape,
                    validate_empty=True,
                )

            if val_np.ndim == 0:
                return torch.tensor(
                    float(val_np.item()), dtype=out_dtype, device=p.device
                )
            return torch.as_tensor(val_np, dtype=out_dtype, device=p.device)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(
            ctx: Any, grad_output: torch.Tensor
        ) -> tuple[torch.Tensor, None, None, None, None]:
            (grad_t,) = ctx.saved_tensors
            if ctx.is_multi:
                grad_p = (grad_output.unsqueeze(-1) * grad_t).sum(dim=-2)
            else:
                grad_p = grad_output.unsqueeze(-1) * grad_t
            return grad_p, None, None, None, None

    _EXPECTATION_FN_CLS = _ExpectationFn
    return _EXPECTATION_FN_CLS


def expectation(
    circuit: Circuit, params: Any, observable: Any, state: Any = None
) -> torch.Tensor:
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
