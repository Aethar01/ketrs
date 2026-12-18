"""Convert PennyLane circuits and observables to ketrs objects.

Supports both PennyLane Classic (``pennylane``) and PennyLane 2.0
(``pennylane2``) tapes, operation lists, and QNodes via duck-typing, with no
runtime dependency on PennyLane unless you import this module.

Wire ordering: each PennyLane wire ``wires[i]`` maps to ketrs qubit ``i``.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from ketrs import Circuit, Parameter, PauliSum

__all__ = ["from_pennylane", "pauli_sum_from_pennylane"]

# PennyLane gate name -> (ketrs method name, expected param count, expected wire count)
_DIRECT: dict[str, tuple[str, int, int]] = {
    "Hadamard": ("h", 0, 1),
    "H": ("h", 0, 1),
    "PauliX": ("x", 0, 1),
    "X": ("x", 0, 1),
    "PauliY": ("y", 0, 1),
    "Y": ("y", 0, 1),
    "PauliZ": ("z", 0, 1),
    "Z": ("z", 0, 1),
    "S": ("s", 0, 1),
    "T": ("t", 0, 1),
    "RX": ("rx", 1, 1),
    "RY": ("ry", 1, 1),
    "RZ": ("rz", 1, 1),
    "PhaseShift": ("p", 1, 1),
    "CNOT": ("cx", 0, 2),
    "CX": ("cx", 0, 2),
    "CY": ("cy", 0, 2),
    "CZ": ("cz", 0, 2),
    "SWAP": ("swap", 0, 2),
    "Toffoli": ("ccx", 0, 3),
    "CCX": ("ccx", 0, 3),
    "CSWAP": ("cswap", 0, 3),
    "CRX": ("crx", 1, 2),
    "CRY": ("cry", 1, 2),
    "CRZ": ("crz", 1, 2),
    "ControlledPhaseShift": ("cp", 1, 2),
    "CPhase": ("cp", 1, 2),
    "IsingXX": ("rxx", 1, 2),
    "IsingYY": ("ryy", 1, 2),
    "IsingZZ": ("rzz", 1, 2),
}

_IGNORED = {"Identity", "I", "Barrier", "WireCut", "Snapshot"}


class _ParamBox:
    """Float64-like symbolic wrapper around a ``ketrs.Parameter`` expression.

    Exposes ``dtype = np.float64``, ``shape = ()``, ``ndim = 0`` and disables
    NumPy ufunc hijacking (``__array_ufunc__ = None``) so PennyLane 2.0's
    ``autoray`` / ``arg_specs`` validation and left-hand NumPy constants work
    seamlessly inside gates and templates (e.g. ``StronglyEntanglingLayers``).
    """

    __array_ufunc__ = None
    dtype = np.dtype(np.float64)
    shape: tuple[int, ...] = ()
    ndim = 0
    size = 1

    def __init__(self, expr: Parameter):
        self.expr = expr

    @staticmethod
    def _unwrap(other: Any) -> Parameter | float:
        if isinstance(other, _ParamBox):
            return other.expr
        if isinstance(other, Parameter):
            return other
        arr = np.asarray(other)
        if arr.ndim > 0:
            raise TypeError(
                "cannot combine scalar _ParamBox with non-scalar array directly"
            )
        return float(arr.astype(np.float64).item())

    def _binop_maybe_array(
        self, other: Any, scalar_fn, array_fn
    ) -> _ParamBox | _ParamArray:
        if isinstance(other, _ParamArray):
            return array_fn(other)
        if isinstance(other, np.ndarray) and other.ndim > 0:
            out = np.empty(other.shape, dtype=object)
            for idx, val in np.ndenumerate(other):
                out[idx] = scalar_fn(float(val))
            return _ParamArray(out)
        return scalar_fn(self._unwrap(other))

    def __add__(self, other: Any) -> _ParamBox | _ParamArray:
        return self._binop_maybe_array(
            other, lambda x: _ParamBox(self.expr + x), lambda a: a.__radd__(self)
        )

    def __radd__(self, other: Any) -> _ParamBox | _ParamArray:
        return self._binop_maybe_array(
            other, lambda x: _ParamBox(x + self.expr), lambda a: a.__add__(self)
        )

    def __sub__(self, other: Any) -> _ParamBox | _ParamArray:
        return self._binop_maybe_array(
            other, lambda x: _ParamBox(self.expr - x), lambda a: a.__rsub__(self)
        )

    def __rsub__(self, other: Any) -> _ParamBox | _ParamArray:
        return self._binop_maybe_array(
            other, lambda x: _ParamBox(x - self.expr), lambda a: a.__sub__(self)
        )

    @staticmethod
    def _require_scalar_factor(x: Parameter | float, op: str) -> float:
        if isinstance(x, Parameter):
            raise TypeError(
                f"{op} of symbolic parameters is not affine; ketrs supports affine parameter expressions only"
            )
        return float(x)

    def __mul__(self, other: Any) -> _ParamBox | _ParamArray:
        return self._binop_maybe_array(
            other,
            lambda x: _ParamBox(
                self.expr * self._require_scalar_factor(x, "multiplication")
            ),
            lambda a: a.__rmul__(self),
        )

    def __rmul__(self, other: Any) -> _ParamBox | _ParamArray:
        return self._binop_maybe_array(
            other,
            lambda x: _ParamBox(
                self._require_scalar_factor(x, "multiplication") * self.expr
            ),
            lambda a: a.__mul__(self),
        )

    def __truediv__(self, other: Any) -> _ParamBox | _ParamArray:
        return self._binop_maybe_array(
            other,
            lambda x: _ParamBox(self.expr / self._require_scalar_factor(x, "division")),
            lambda _a: (_ for _ in ()).throw(
                TypeError(
                    "division by symbolic parameter is not affine; ketrs supports affine parameter expressions only"
                )
            ),
        )

    def __rtruediv__(self, other: Any) -> _ParamBox:
        _ = other
        raise TypeError(
            "division by symbolic parameter is not affine; ketrs supports affine parameter expressions only"
        )

    def __neg__(self) -> _ParamBox:
        return _ParamBox(-self.expr)

    def __pos__(self) -> _ParamBox:
        return self


class _ParamArray:
    """Float64-like N-D container of ``_ParamBox`` symbolic parameters."""

    __array_ufunc__ = None
    dtype = np.dtype(np.float64)

    def __init__(self, arr: np.ndarray):
        self._arr = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def size(self) -> int:
        return self._arr.size

    @property
    def T(self) -> _ParamArray:
        return _ParamArray(self._arr.T)

    def transpose(self, *axes: Any) -> _ParamArray:
        return _ParamArray(self._arr.transpose(*axes))

    def copy(self) -> _ParamArray:
        return _ParamArray(self._arr.copy())

    def astype(self, dtype: Any, copy: bool = True) -> _ParamArray:
        _ = dtype
        return self.copy() if copy else self

    def __len__(self) -> int:
        return len(self._arr)

    def __iter__(self):
        for item in self._arr:
            yield item if isinstance(item, _ParamBox) else _ParamArray(item)

    @staticmethod
    def _wrap(out: Any) -> Any:
        if isinstance(out, np.ndarray):
            if out.ndim == 0:
                return out.item()
            return _ParamArray(out)
        return out

    def __getitem__(self, idx: Any) -> Any:
        return self._wrap(self._arr[idx])

    def reshape(self, *shape: Any) -> Any:
        return self._wrap(self._arr.reshape(*shape))

    def ravel(self) -> _ParamArray:
        return _ParamArray(self._arr.ravel())

    def flatten(self) -> _ParamArray:
        return _ParamArray(self._arr.flatten())

    def tolist(self) -> Any:
        return self._arr.tolist()

    def _binop(self, other: Any, fn) -> Any:
        rhs = other._arr if isinstance(other, _ParamArray) else other
        return self._wrap(fn(self._arr, rhs))

    def __add__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: b + a)

    def __sub__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: b - a)

    def __mul__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: b * a)

    def __truediv__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> Any:
        return self._binop(other, lambda a, b: b / a)

    def __neg__(self) -> _ParamArray:
        return _ParamArray(-self._arr)

    def __pos__(self) -> _ParamArray:
        return self


def _wire_list(wires: Any) -> list[Any]:
    if hasattr(wires, "tolist"):
        return list(wires.tolist())
    return list(wires)


def _is_sympy_expr(val: Any) -> bool:
    return (
        hasattr(val, "free_symbols") and hasattr(val, "diff") and hasattr(val, "subs")
    )


def _is_trainable_value(val: Any) -> bool:
    """Return True if ``val`` (or a nested list/tuple element) carries an
    explicit trainable marker (``requires_grad=True`` or symbolic param).
    """
    if isinstance(val, (_ParamBox, _ParamArray, Parameter)):
        return True
    if getattr(val, "requires_grad", False):
        return True
    if _is_sympy_expr(val):
        return True
    if isinstance(val, (list, tuple)):
        return any(_is_trainable_value(v) for v in val)
    return False


def _is_numeric_param_arg(val: Any) -> bool:
    """Return True if ``val`` is a floating-point scalar or numeric ndarray
    eligible for symbolic tracing when ``parametric=True`` on a QNode/function.
    """
    if isinstance(val, (bool, str, bytes)):
        return False
    if isinstance(val, (float, np.floating)):
        return True
    if isinstance(val, (_ParamBox, _ParamArray, Parameter)):
        return True
    if hasattr(val, "dtype") and hasattr(val, "shape"):
        try:
            dt = np.dtype(val.dtype)
            return np.issubdtype(dt, np.floating)
        except TypeError:
            return False
    return False


def _symbolize_arg(
    val: Any, alloc_circ: Circuit, *, all_numeric: bool, state: dict[str, bool]
) -> Any:
    """Replace trainable (or all floating-point when ``all_numeric=True``)
    arguments with ``_ParamBox`` / ``_ParamArray`` backed by ``alloc_circ``.
    """
    if isinstance(val, (_ParamBox, _ParamArray)):
        state["did_symbolize"] = True
        return val
    if isinstance(val, Parameter):
        state["did_symbolize"] = True
        return _ParamBox(val)
    if _is_sympy_expr(val):
        state["did_symbolize"] = True
        return val
    should_trace = (all_numeric and _is_numeric_param_arg(val)) or bool(
        getattr(val, "requires_grad", False)
    )
    if should_trace:
        arr = np.asarray(
            val.detach().cpu().numpy() if hasattr(val, "detach") else val,
            dtype=np.float64,
        )
        state["did_symbolize"] = True
        if arr.ndim == 0:
            return _ParamBox(alloc_circ.parameter())
        params = alloc_circ.parameters(int(arr.size))
        boxes = np.empty(arr.size, dtype=object)
        for i, p in enumerate(params):
            boxes[i] = _ParamBox(p)
        return _ParamArray(boxes.reshape(arr.shape))
    if isinstance(val, list):
        return [
            _symbolize_arg(v, alloc_circ, all_numeric=all_numeric, state=state)
            for v in val
        ]
    if isinstance(val, tuple):
        return tuple(
            _symbolize_arg(v, alloc_circ, all_numeric=all_numeric, state=state)
            for v in val
        )
    return val


def _pennylane_module_order(source: Any = None) -> list[str]:
    """Order ``pennylane2`` / ``pennylane`` candidates using the owner module
    of ``source`` first, then already-loaded packages in ``sys.modules``, so we
    never trace a Classic QNode inside PennyLane 2.0's queue or import both
    packages unnecessarily.
    """
    ordered: list[str] = []
    if source is not None:
        owner = type(source).__module__.split(".")[0]
        if owner in ("pennylane2", "pennylane"):
            ordered.append(owner)
        fn = getattr(source, "func", source)
        globs = getattr(fn, "__globals__", None)
        if isinstance(globs, dict):
            for val in globs.values():
                mod_name = getattr(val, "__name__", "")
                if mod_name in ("pennylane2", "pennylane") and mod_name not in ordered:
                    ordered.append(mod_name)
    for name in ("pennylane2", "pennylane"):
        if name in sys.modules and name not in ordered:
            ordered.append(name)
    if not ordered:
        ordered = ["pennylane2", "pennylane"]
    return ordered


def _get_pennylane_queuing_candidates(source: Any = None) -> list[tuple[Any, Any]]:
    out: list[tuple[Any, Any]] = []
    for mod_name in _pennylane_module_order(source):
        try:
            qml = __import__(mod_name)
            q_cls = getattr(getattr(qml, "queuing", None), "AnnotatedQueue", None)
            ts_cls = getattr(getattr(qml, "tape", None), "QuantumScript", None)
            if q_cls is not None:
                out.append((q_cls, ts_cls))
        except ImportError:
            continue
    return out


def _trace_callable_symbolically(
    source: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    all_numeric: bool,
) -> tuple[list[Any], list[Any], int] | None:
    """Trace a PennyLane QNode or quantum function with symbolic ``_ParamBox`` /
    ``_ParamArray`` inputs so shared parameters and affine expressions survive.
    """
    candidates = _get_pennylane_queuing_candidates(source)
    if not candidates:
        return None
    fn = getattr(source, "func", source)
    if not callable(fn):
        return None
    alloc_circ = Circuit(1)
    state = {"did_symbolize": False}
    sym_args = tuple(
        _symbolize_arg(a, alloc_circ, all_numeric=all_numeric, state=state)
        for a in args
    )
    sym_kwargs = {
        k: _symbolize_arg(v, alloc_circ, all_numeric=all_numeric, state=state)
        for k, v in kwargs.items()
    }
    if not state["did_symbolize"]:
        return None

    dev = getattr(source, "device", None)
    dev_wires_raw = getattr(dev, "wires", None)
    dev_wires = _wire_list(dev_wires_raw) if dev_wires_raw is not None else []

    last_res: tuple[list[Any], list[Any], int] | None = None
    for q_cls, ts_cls in candidates:
        with q_cls() as q:
            fn(*sym_args, **sym_kwargs)
        if ts_cls is not None and hasattr(ts_cls, "from_queue"):
            tape = ts_cls.from_queue(q)
            ops = list(tape.operations)
            op_wires = (
                _wire_list(tape.wires) if hasattr(tape, "wires") else _infer_wires(ops)
            )
        else:
            ops = [op for op in q.queue if not _is_measurement_process(op)]
            op_wires = _infer_wires(ops)
        if dev_wires:
            wires = list(dev_wires)
            for w in op_wires:
                if w not in wires:
                    wires.append(w)
        else:
            wires = op_wires
        last_res = (ops, wires, alloc_circ.n_parameters)
        if ops:
            return last_res
    return last_res


def _is_measurement_process(obj: Any) -> bool:
    cls_names = [c.__name__ for c in type(obj).__mro__]
    return any(
        n
        in (
            "MeasurementProcess",
            "ExpectationMP",
            "SampleMP",
            "CountsMP",
            "StateMP",
            "ProbabilityMP",
            "VarianceMP",
        )
        for n in cls_names
    )


def _extract_operations(
    source: Any,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> tuple[list[Any], list[Any]]:
    """Return ``(operations, wire_order)`` from a tape, QNode, or op sequence."""
    kwargs = kwargs or {}
    if hasattr(source, "operations"):
        ops = list(source.operations)
        wires = (
            _wire_list(source.wires) if hasattr(source, "wires") else _infer_wires(ops)
        )
        return ops, wires
    if callable(source):
        # Prefer PennyLane >= 0.37 / 2.0 workflow.construct_tape for QNodes.
        is_qnode = hasattr(source, "func") and (
            hasattr(source, "device") or hasattr(source, "construct")
        )
        if is_qnode:
            for mod_name in _pennylane_module_order(source):
                try:
                    qml = __import__(mod_name)
                    construct_tape = getattr(
                        getattr(qml, "workflow", None), "construct_tape", None
                    )
                except ImportError:
                    construct_tape = None
                if construct_tape is not None:
                    tape = construct_tape(source)(*args, **kwargs)
                    return _extract_operations(tape)
            if hasattr(source, "construct"):
                source.construct(args, kwargs)
                tape = getattr(source, "tape", None) or getattr(source, "qtape", None)
                if tape is None:
                    raise ValueError("could not extract tape from PennyLane QNode")
                return _extract_operations(tape)
        # Plain quantum function without QNode wrapper.
        candidates = _get_pennylane_queuing_candidates(source)
        last_pair: tuple[list[Any], list[Any]] | None = None
        for q_cls, ts_cls in candidates:
            with q_cls() as q:
                source(*args, **kwargs)
            if ts_cls is not None and hasattr(ts_cls, "from_queue"):
                ops, wires = _extract_operations(ts_cls.from_queue(q))
            else:
                ops = [op for op in q.queue if not _is_measurement_process(op)]
                wires = _infer_wires(ops)
            last_pair = (ops, wires)
            if ops:
                return last_pair
        if last_pair is not None:
            return last_pair
    if isinstance(source, Sequence):
        ops = list(source)
        return ops, _infer_wires(ops)
    raise TypeError(
        "expected a PennyLane QuantumTape/QuantumScript, QNode, or sequence of operations"
    )


def _is_nonneg_int(w: Any) -> bool:
    return isinstance(w, (int, np.integer)) and not isinstance(w, bool) and int(w) >= 0


def _default_wire_order(
    inferred: list[Any], *, require_explicit_non_int: bool
) -> list[Any]:
    if not inferred:
        return []
    if all(_is_nonneg_int(w) for w in inferred):
        return list(range(max(int(w) for w in inferred) + 1))
    if require_explicit_non_int:
        raise ValueError(
            "pass `wires=...` explicitly to pauli_sum_from_pennylane when using non-integer wire labels"
        )
    return inferred


def _infer_wires(ops: Sequence[Any]) -> list[Any]:
    seen: list[Any] = []
    for op in ops:
        for w in _wire_list(getattr(op, "wires", ())):
            if w not in seen:
                seen.append(w)
    return seen


def _max_existing_param_index(ops: Sequence[Any]) -> int:
    """Return the highest ``ketrs.Parameter`` index already present in ``ops``
    (or ``-1`` if none), so fresh ``circ.parameter()`` allocations never collide
    with pre-existing parameter indices.
    """
    max_idx = -1

    def _visit_val(val: Any) -> None:
        nonlocal max_idx
        if isinstance(val, _ParamBox):
            val = val.expr
        if isinstance(val, Parameter):
            for idx, _ in val.terms:
                max_idx = max(max_idx, idx)
        elif isinstance(val, _ParamArray):
            for item in val._arr.flat:
                _visit_val(item)

    def _visit_op(op: Any) -> None:
        for p in getattr(op, "parameters", getattr(op, "data", ())):
            _visit_val(p)
        base = getattr(op, "base", None)
        if base is not None:
            _visit_op(base)

    for op in ops:
        _visit_op(op)
    return max_idx


def _scalar(val: Any) -> float:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    arr = np.asarray(val)
    if arr.ndim != 0:
        arr = arr.reshape(())
    item = arr.item()
    if isinstance(item, (complex, np.complexfloating)):
        if abs(item.imag) > 1e-12:
            raise ValueError(f"expected real scalar, got complex value {item!r}")
        return float(item.real)
    return float(item)


def _sympy_real_float(expr: Any) -> float:
    val = complex(expr.evalf()) if hasattr(expr, "evalf") else complex(expr)
    if abs(val.imag) > 1e-12:
        raise TypeError(f"complex symbolic angle coefficient {expr!r} is not supported")
    return float(val.real)


def _ensure_param_capacity(circ: Circuit, expr: Parameter) -> None:
    terms = expr.terms
    if terms:
        need = max(idx for idx, _ in terms) + 1
        if need > circ.n_parameters:
            circ.parameters(need - circ.n_parameters)


def _angle(
    val: Any,
    circ: Circuit,
    param_mode: Literal["auto", "all", "none"],
    sym_map: dict[Any, Parameter],
) -> float | Parameter:
    """Convert a PennyLane gate angle into a float or affine ``ketrs.Parameter``."""
    if isinstance(val, _ParamBox):
        if param_mode == "none":
            raise ValueError(
                "cannot bind symbolic ketrs.Parameter with parametric=False"
            )
        _ensure_param_capacity(circ, val.expr)
        return val.expr
    if isinstance(val, Parameter):
        if param_mode == "none":
            raise ValueError(
                "cannot bind symbolic ketrs.Parameter with parametric=False"
            )
        _ensure_param_capacity(circ, val)
        return val
    # SymPy-style symbolic expressions: convert any affine expression (including
    # symbolic constants like `pi * x + sqrt(2)`) to affine ketrs.Parameters.
    if _is_sympy_expr(val):
        expanded = val.expand() if hasattr(val, "expand") else val
        free = sorted(getattr(expanded, "free_symbols", ()), key=lambda s: str(s))
        if not free:
            return _sympy_real_float(expanded)
        if param_mode == "none":
            raise ValueError(
                f"cannot bind symbolic expression {val!r} with parametric=False"
            )
        const_expr = expanded.subs({s: 0 for s in free})
        if const_expr.free_symbols:
            raise TypeError(
                f"nonlinear symbolic angle {val!r} is not supported; ketrs supports affine parameter expressions"
            )
        const_val = _sympy_real_float(const_expr)
        reconstructed = const_expr
        acc: float | Parameter = const_val
        for sym in free:
            coeff_expr = expanded.diff(sym)
            if coeff_expr.free_symbols:
                raise TypeError(
                    f"nonlinear symbolic angle {val!r} is not supported; ketrs supports affine parameter expressions"
                )
            cf = _sympy_real_float(coeff_expr)
            reconstructed = reconstructed + coeff_expr * sym
            if sym not in sym_map:
                sym_map[sym] = circ.parameter()
            acc = acc + sym_map[sym] * cf
        residual = (
            (expanded - reconstructed).simplify()
            if hasattr(expanded, "simplify")
            else (expanded - reconstructed)
        )
        if residual != 0:
            raise TypeError(
                f"nonlinear symbolic angle {val!r} is not supported; ketrs supports affine parameter expressions"
            )
        return acc
    if param_mode == "all":
        return circ.parameter()
    if param_mode == "auto" and getattr(val, "requires_grad", False):
        return circ.parameter()
    return _scalar(val)


def _normalize_control_values(raw: Any, n_controls: int) -> list[bool]:
    """Normalize PennyLane ``control_values`` (None, bool/int, bitstring, list, or ndarray)."""
    if raw is None:
        return [True] * n_controls
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raw = raw.item()
    if isinstance(raw, str):
        if len(raw) != n_controls or any(ch not in ("0", "1") for ch in raw):
            raise ValueError(
                f"invalid control_values bitstring {raw!r} for {n_controls} controls"
            )
        return [ch == "1" for ch in raw]
    if isinstance(raw, (bool, int, np.bool_, np.integer)):
        if n_controls != 1:
            raise ValueError(
                f"scalar control_values {raw!r} does not match {n_controls} controls"
            )
        return [bool(raw)]
    vals = list(raw)
    if len(vals) != n_controls:
        raise ValueError(f"expected {n_controls} control_values, got {len(vals)}")
    out: list[bool] = []
    for v in vals:
        if isinstance(v, str):
            if v not in ("0", "1"):
                raise ValueError(f"invalid control value {v!r}")
            out.append(v == "1")
        else:
            out.append(bool(v))
    return out


def _append_op(
    circ: Circuit,
    op: Any,
    wire_map: dict[Any, int],
    param_mode: Literal["auto", "all", "none"],
    sym_map: dict[Any, Parameter],
) -> None:
    name = getattr(op, "name", type(op).__name__)
    if name in _IGNORED:
        return

    wires = [wire_map[w] for w in _wire_list(getattr(op, "wires", ()))]
    params = list(getattr(op, "parameters", getattr(op, "data", ())))

    # Adjoint wrapper: invert inner operation cleanly while preserving parameter indices.
    if name.startswith("Adjoint(") or (
        hasattr(op, "base") and type(op).__name__ in ("Adjoint", "Adjoint2")
    ):
        base = getattr(op, "base", None)
        if base is not None:
            sub = Circuit(circ.n_qubits)
            if circ.n_parameters > 0:
                sub.parameters(circ.n_parameters)
            _append_op(sub, base, wire_map, param_mode, sym_map)
            if sub.n_parameters > circ.n_parameters:
                circ.parameters(sub.n_parameters - circ.n_parameters)
            if not sub.is_unitary:
                raise ValueError(
                    f"cannot take Adjoint of non-unitary PennyLane operation {name!r}"
                )
            circ.extend(sub.inverse())
            return

    # Controlled wrapper: delegate to Circuit.control with optional 0-control X wrappers.
    if (
        type(op).__name__
        in ("Controlled", "ControlledOp", "Controlled2", "ControlledOp2")
        and hasattr(op, "base")
        and hasattr(op, "control_wires")
    ):
        ctrl_wires = [wire_map[w] for w in _wire_list(op.control_wires)]
        raw_cv = getattr(op, "control_values", None)
        if raw_cv is None:
            raw_cv = getattr(op, "hyperparameters", {}).get("control_values")
        ctrl_vals = _normalize_control_values(raw_cv, len(ctrl_wires))
        zeros = [q for q, val in zip(ctrl_wires, ctrl_vals) if not val]
        for q in zeros:
            circ.x(q)
        sub = Circuit(circ.n_qubits)
        if circ.n_parameters > 0:
            sub.parameters(circ.n_parameters)
        _append_op(sub, op.base, wire_map, param_mode, sym_map)
        if sub.n_parameters > circ.n_parameters:
            circ.parameters(sub.n_parameters - circ.n_parameters)
        circ.extend(sub.control(ctrl_wires))
        for q in zeros:
            circ.x(q)
        return

    if name in _DIRECT:
        method, n_p, n_w = _DIRECT[name]
        if len(params) == n_p and len(wires) == n_w:
            args = [_angle(p, circ, param_mode, sym_map) for p in params] + wires
            getattr(circ, method)(*args)
            return

    if name == "SX" and len(wires) == 1:
        a, b = 0.5 + 0.5j, 0.5 - 0.5j
        circ.unitary([[a, b], [b, a]], wires[0])
        return

    if name == "Rot" and len(params) == 3 and len(wires) == 1:
        # PennyLane Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi).
        phi, theta, omega = (_angle(p, circ, param_mode, sym_map) for p in params)
        circ.rz(phi, wires[0]).ry(theta, wires[0]).rz(omega, wires[0])
        return

    if name == "MultiControlledX" and len(wires) >= 2:
        raw_cv = getattr(op, "control_values", None)
        if raw_cv is None:
            raw_cv = getattr(op, "hyperparameters", {}).get("control_values")
        ctrls, target = wires[:-1], wires[-1]
        ctrl_vals = _normalize_control_values(raw_cv, len(ctrls))
        zeros = [q for q, val in zip(ctrls, ctrl_vals) if not val]
        for q in zeros:
            circ.x(q)
        circ.mcx(ctrls, target)
        for q in zeros:
            circ.x(q)
        return

    if name == "PauliRot" and len(params) == 1:
        word = getattr(op, "hyperparameters", {}).get("pauli_word")
        if word is None and hasattr(op, "pauli_word"):
            word = op.pauli_word
        if word is not None:
            word_str = str(word)
            if len(word_str) != len(wires):
                raise ValueError(
                    f"PauliRot word {word_str!r} length ({len(word_str)}) does not match wires ({len(wires)})"
                )
            theta = _angle(params[0], circ, param_mode, sym_map)
            label = ["I"] * circ.n_qubits
            for p_char, q in zip(word_str, wires):
                label[circ.n_qubits - 1 - q] = p_char
            circ.pauli_rotation(theta, "".join(label))
            return

    if name == "GlobalPhase" and len(params) == 1:
        # PennyLane GlobalPhase(phi) applies exp(-i phi) I.
        val = params[0]
        if isinstance(val, (_ParamBox, Parameter)) or _is_sympy_expr(val):
            raise ValueError("symbolic GlobalPhase is not supported in ketrs")
        circ.global_phase -= _scalar(val)
        return

    if name == "QubitUnitary" and len(params) == 1 and len(wires) in (1, 2):
        raw_mat = params[0]
        if hasattr(raw_mat, "detach"):
            raw_mat = raw_mat.detach().cpu().numpy()
        mat = np.asarray(raw_mat, dtype=complex)
        if len(wires) == 1:
            circ.unitary(mat.tolist(), wires[0])
        else:
            # PennyLane QubitUnitary on [w0, w1] uses big-endian index 2*b(w0) + b(w1);
            # ketrs unitary2(mat, q0, q1) uses little-endian index 2*b(q1) + b(q0).
            # Passing (wires[1], wires[0]) aligns the two conventions exactly.
            circ.unitary2(mat.tolist(), wires[1], wires[0])
        return

    if name == "Reset" and len(wires) == 1:
        circ.reset(wires[0])
        return

    # Fall back to PennyLane's own decomposition for composite gates & templates.
    if hasattr(op, "decomposition"):
        decomp = op.decomposition()
        if decomp:
            for sub_op in decomp:
                _append_op(circ, sub_op, wire_map, param_mode, sym_map)
            return

    raise NotImplementedError(
        f"unsupported PennyLane operation {name!r} on wires {wires}"
    )


def from_pennylane(
    source: Any,
    wires: Sequence[Any] | None = None,
    *,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    parametric: Literal["auto"] | bool = "auto",
) -> Circuit:
    """Convert a PennyLane tape, QNode, quantum function, or operation list
    into a ketrs ``Circuit``.

    Parameters
    ----------
    source:
        A PennyLane ``QuantumTape`` / ``QuantumScript``, a ``QNode``, a
        quantum function, or a sequence of PennyLane operations.
    wires:
        Optional explicit wire ordering mapping ``wires[i]`` to ketrs qubit ``i``.
        When omitted and all wire labels are non-negative integers, wire ``k``
        maps directly to ketrs qubit ``k`` (width ``max(wires) + 1``), matching
        ``pauli_sum_from_pennylane``.
    args, kwargs:
        Arguments forwarded when ``source`` is a ``QNode`` or quantum function.
    parametric:
        Controls how gate angles are converted:
        - ``"auto"`` (default): preserves ``ketrs.Parameter``, SymPy affine
          expressions, and tensors/arrays marked ``requires_grad=True`` as
          ``ketrs.Parameter``s; plain floats and plain NumPy arrays stay bound.
        - ``True``: traces QNodes / quantum functions symbolically (invoking
          the underlying quantum function directly, bypassing QNode-level
          transform pipelines, while preserving parameter sharing, weight array
          shapes, affine expressions like ``2*w[0] - w[1] + 0.5``, and templates
          such as ``StronglyEntanglingLayers``) or promotes all rotation angles
          on a tape / op sequence into ``ketrs.Parameter``s.
        - ``False``: binds all parameters to concrete floats (raises
          ``ValueError`` if symbolic parameters with no numeric value appear).
    """
    if parametric not in ("auto", True, False):
        raise ValueError(
            f"parametric must be 'auto', True, or False, got {parametric!r}"
        )
    kwargs = kwargs or {}

    prealloc_params = 0
    traced_symbolically = False
    if (
        callable(source)
        and not hasattr(source, "operations")
        and parametric is not False
    ):
        want_symbolic = (
            parametric is True
            or any(_is_trainable_value(a) for a in args)
            or any(_is_trainable_value(v) for v in kwargs.values())
        )
        if want_symbolic:
            try:
                traced = _trace_callable_symbolically(
                    source, args, kwargs, all_numeric=(parametric is True)
                )
            except (TypeError, ValueError, AttributeError) as exc:
                if parametric is True:
                    raise ValueError(
                        f"symbolic tracing failed with parametric=True: {exc}. "
                        "Use parametric=False to convert bound floats, or express "
                        "gate angles as affine functions of the arguments."
                    ) from exc
                warnings.warn(
                    f"symbolic PennyLane tracing fell back to tape extraction: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                traced = None
            if traced is not None:
                ops, inferred_wires, prealloc_params = traced
                traced_symbolically = True

    if not traced_symbolically:
        ops, inferred_wires = _extract_operations(source, args=args, kwargs=kwargs)

    # Preallocate up to the highest pre-existing Parameter index across ops so
    # fresh circ.parameter() calls never collide with existing indices.
    existing_max = _max_existing_param_index(ops)
    prealloc_params = max(prealloc_params, existing_max + 1)

    wire_order = (
        list(wires)
        if wires is not None
        else _default_wire_order(inferred_wires, require_explicit_non_int=False)
    )
    wire_map = {w: i for i, w in enumerate(wire_order)}
    circ = Circuit(len(wire_order))
    if prealloc_params > 0:
        circ.parameters(prealloc_params)

    if traced_symbolically:
        # Symbolic arguments are already `_ParamBox` expressions; keep any other
        # constant gate angles inside the QNode body as concrete floats.
        param_mode: Literal["auto", "all", "none"] = "auto"
    elif parametric is True:
        param_mode = "all"
    elif parametric is False:
        param_mode = "none"
    else:
        param_mode = "auto"

    sym_map: dict[Any, Parameter] = {}
    for op in ops:
        _append_op(circ, op, wire_map, param_mode, sym_map)
    return circ


_PAULI_CHAR = {
    "Identity": "I",
    "I": "I",
    "PauliX": "X",
    "X": "X",
    "PauliY": "Y",
    "Y": "Y",
    "PauliZ": "Z",
    "Z": "Z",
}


def _extract_pauli_terms(obs: Any) -> list[tuple[float, dict[Any, str]]]:
    """Recursively flatten a PennyLane Pauli observable into ``(coeff, {wire: char})``."""
    name = getattr(obs, "name", type(obs).__name__)
    cls_name = type(obs).__name__

    # LinearCombination / Hamiltonian: has .coeffs and .ops
    if cls_name in ("LinearCombination", "LinearCombination2", "Hamiltonian") or (
        hasattr(obs, "coeffs") and hasattr(obs, "ops")
    ):
        coeffs = obs.coeffs
        ops = obs.ops
        out: list[tuple[float, dict[Any, str]]] = []
        for c, sub in zip(coeffs, ops):
            cf = _scalar(c)
            for sc, mapping in _extract_pauli_terms(sub):
                out.append((cf * sc, mapping))
        return out

    # Sum: has .operands
    if (cls_name in ("Sum", "Sum2") or name == "Sum") and hasattr(obs, "operands"):
        out = []
        for sub in obs.operands:
            out.extend(_extract_pauli_terms(sub))
        return out

    # SProd: has .scalar and .base
    if (
        (cls_name in ("SProd", "SProd2") or name == "SProd")
        and hasattr(obs, "scalar")
        and hasattr(obs, "base")
    ):
        sf = _scalar(obs.scalar)
        return [(sf * sc, mapping) for sc, mapping in _extract_pauli_terms(obs.base)]

    # Prod / Tensor: has .operands or .obs
    if (cls_name in ("Prod", "Prod2", "Tensor") or name in ("Prod", "Tensor")) and (
        hasattr(obs, "operands") or hasattr(obs, "obs")
    ):
        factors = list(getattr(obs, "operands", getattr(obs, "obs", ())))
        acc: list[tuple[float, dict[Any, str]]] = [(1.0, {})]
        for factor in factors:
            sub_terms = _extract_pauli_terms(factor)
            next_acc: list[tuple[float, dict[Any, str]]] = []
            for c1, m1 in acc:
                for c2, m2 in sub_terms:
                    merged = dict(m1)
                    for w, p in m2.items():
                        if w in merged and merged[w] != "I" and p != "I":
                            raise ValueError(
                                f"repeated non-identity Pauli on wire {w!r}; simplify observable first"
                            )
                        if p != "I":
                            merged[w] = p
                    next_acc.append((c1 * c2, merged))
            acc = next_acc
        return acc

    if name in _PAULI_CHAR:
        ch = _PAULI_CHAR[name]
        ws = _wire_list(getattr(obs, "wires", ()))
        if ch == "I":
            return [(1.0, {})]
        if len(ws) != 1:
            raise ValueError(f"expected single wire for {name}, got {ws}")
        return [(1.0, {ws[0]: ch})]

    raise ValueError(f"unsupported PennyLane observable {obs!r} ({cls_name})")


def pauli_sum_from_pennylane(
    observable: Any,
    wires: Sequence[Any] | None = None,
) -> PauliSum:
    """Convert a PennyLane Pauli observable / Hamiltonian into a ketrs ``PauliSum``.

    Wire ``wires[i]`` maps to ketrs qubit ``i`` (rightmost character in ketrs
    Pauli labels is qubit ``0``). When ``wires`` is omitted and all observable
    wires are non-negative integers, wire ``k`` maps directly to qubit ``k``
    (matching ``from_pennylane``); for non-integer wire labels, pass ``wires``
    explicitly.
    """
    terms = _extract_pauli_terms(observable)
    if wires is None:
        inferred: list[Any] = []
        if hasattr(observable, "wires"):
            inferred = _wire_list(observable.wires)
        for _, mapping in terms:
            for w in mapping:
                if w not in inferred:
                    inferred.append(w)
        wire_order = _default_wire_order(inferred, require_explicit_non_int=True)
    else:
        wire_order = list(wires)
    n = len(wire_order)
    wire_map = {w: i for i, w in enumerate(wire_order)}
    pairs: list[tuple[str, float]] = []
    for coeff, mapping in terms:
        chars = ["I"] * n
        for w, ch in mapping.items():
            if w not in wire_map:
                raise ValueError(f"observable wire {w!r} not in wires={wire_order!r}")
            chars[n - 1 - wire_map[w]] = ch
        pairs.append(("".join(chars), coeff))
    return PauliSum(pairs)
