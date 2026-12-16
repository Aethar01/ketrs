"""Convert PennyLane circuits and observables to ketrs objects.

Supports both PennyLane Classic (``pennylane``) and PennyLane 2.0
(``pennylane2``) tapes, operation lists, and QNodes via duck-typing, with no
runtime dependency on PennyLane unless you import this module.

Wire ordering: each PennyLane wire ``wires[i]`` maps to ketrs qubit ``i``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ketrs import Circuit, PauliSum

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


def _wire_list(wires: Any) -> list[Any]:
    if hasattr(wires, "tolist"):
        return list(wires.tolist())
    return list(wires)


def _extract_operations(source: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> tuple[list[Any], list[Any]]:
    """Return ``(operations, wire_order)`` from a tape, QNode, or op sequence."""
    kwargs = kwargs or {}
    if hasattr(source, "operations"):
        ops = list(source.operations)
        wires = _wire_list(source.wires) if hasattr(source, "wires") else _infer_wires(ops)
        return ops, wires
    if callable(source):
        # Prefer PennyLane >= 0.37 / 2.0 workflow.construct_tape over deprecated QNode.construct.
        for mod_name in ("pennylane2.workflow", "pennylane.workflow"):
            try:
                wf = __import__(mod_name, fromlist=["construct_tape"])
                construct_tape = getattr(wf, "construct_tape", None)
                if construct_tape is not None:
                    tape = construct_tape(source)(*args, **kwargs)
                    return _extract_operations(tape)
            except Exception:
                pass
        if hasattr(source, "construct"):
            source.construct(args, kwargs)
            tape = getattr(source, "tape", None) or getattr(source, "qtape", None)
            if tape is None:
                raise ValueError("could not extract tape from PennyLane QNode")
            return _extract_operations(tape)
    if isinstance(source, Sequence):
        ops = list(source)
        return ops, _infer_wires(ops)
    raise TypeError(
        "expected a PennyLane QuantumTape/QuantumScript, QNode, or sequence of operations"
    )


def _is_nonneg_int(w: Any) -> bool:
    return isinstance(w, (int, np.integer)) and not isinstance(w, bool) and int(w) >= 0


def _default_wire_order(inferred: list[Any], *, require_explicit_non_int: bool) -> list[Any]:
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


def _scalar(val: Any) -> float:
    return float(np.asarray(val, dtype=np.float64).item())


def _normalize_control_values(raw: Any, n_controls: int) -> list[bool]:
    """Normalize PennyLane ``control_values`` (None, bool/int, bitstring, list, or ndarray)."""
    if raw is None:
        return [True] * n_controls
    if isinstance(raw, str):
        if len(raw) != n_controls or any(ch not in ("0", "1") for ch in raw):
            raise ValueError(f"invalid control_values bitstring {raw!r} for {n_controls} controls")
        return [ch == "1" for ch in raw]
    if isinstance(raw, (bool, int, np.bool_, np.integer)):
        if n_controls != 1:
            raise ValueError(f"scalar control_values {raw!r} does not match {n_controls} controls")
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


def _append_op(circ: Circuit, op: Any, wire_map: dict[Any, int]) -> None:
    name = getattr(op, "name", type(op).__name__)
    if name in _IGNORED:
        return

    wires = [wire_map[w] for w in _wire_list(getattr(op, "wires", ()))]
    params = list(getattr(op, "parameters", getattr(op, "data", ())))

    # Adjoint wrapper: invert inner operation cleanly.
    if name.startswith("Adjoint(") or (hasattr(op, "base") and type(op).__name__ == "Adjoint"):
        base = getattr(op, "base", None)
        if base is not None:
            sub = Circuit(circ.n_qubits)
            _append_op(sub, base, wire_map)
            if not sub.is_unitary:
                raise ValueError(f"cannot take Adjoint of non-unitary PennyLane operation {name!r}")
            circ.extend(sub.inverse())
            return

    # Controlled wrapper: delegate to Circuit.control with optional 0-control X wrappers.
    if (
        type(op).__name__ in ("Controlled", "ControlledOp")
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
        _append_op(sub, op.base, wire_map)
        circ.extend(sub.control(ctrl_wires))
        for q in zeros:
            circ.x(q)
        return

    if name in _DIRECT:
        method, n_p, n_w = _DIRECT[name]
        if len(params) == n_p and len(wires) == n_w:
            args = [_scalar(p) for p in params] + wires
            getattr(circ, method)(*args)
            return

    if name == "SX" and len(wires) == 1:
        a, b = 0.5 + 0.5j, 0.5 - 0.5j
        circ.unitary([[a, b], [b, a]], wires[0])
        return

    if name == "Rot" and len(params) == 3 and len(wires) == 1:
        # PennyLane Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi).
        phi, theta, omega = (_scalar(p) for p in params)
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
            theta = _scalar(params[0])
            label = ["I"] * circ.n_qubits
            for p_char, q in zip(word_str, wires):
                label[circ.n_qubits - 1 - q] = p_char
            circ.pauli_rotation(theta, "".join(label))
            return

    if name == "GlobalPhase" and len(params) == 1:
        # PennyLane GlobalPhase(phi) applies exp(-i phi) I.
        circ.global_phase -= _scalar(params[0])
        return

    if name == "QubitUnitary" and len(params) == 1 and len(wires) in (1, 2):
        mat = np.asarray(params[0], dtype=complex)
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
                _append_op(circ, sub_op, wire_map)
            return

    raise NotImplementedError(f"unsupported PennyLane operation {name!r} on wires {wires}")


def from_pennylane(
    source: Any,
    wires: Sequence[Any] | None = None,
    *,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> Circuit:
    """Convert a PennyLane tape, QNode, or operation list into a ketrs ``Circuit``.

    Numeric gate parameters on the tape/QNode are converted as bound floats.

    Parameters
    ----------
    source:
        A PennyLane ``QuantumTape`` / ``QuantumScript``, a ``QNode``, or a
        sequence of PennyLane operations.
    wires:
        Optional explicit wire ordering mapping ``wires[i]`` to ketrs qubit ``i``.
        When omitted and all wire labels are non-negative integers, wire ``k``
        maps directly to ketrs qubit ``k`` (width ``max(wires) + 1``), matching
        ``pauli_sum_from_pennylane``.
    args, kwargs:
        Arguments forwarded when ``source`` is a ``QNode``.
    """
    ops, inferred_wires = _extract_operations(source, args=args, kwargs=kwargs)
    wire_order = (
        list(wires)
        if wires is not None
        else _default_wire_order(inferred_wires, require_explicit_non_int=False)
    )
    wire_map = {w: i for i, w in enumerate(wire_order)}
    circ = Circuit(len(wire_order))
    for op in ops:
        _append_op(circ, op, wire_map)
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

    # LinearCombination / Hamiltonian: has .terms() -> (coeffs, ops)
    if cls_name in ("LinearCombination", "Hamiltonian") or (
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
    if cls_name == "Sum" and hasattr(obs, "operands"):
        out = []
        for sub in obs.operands:
            out.extend(_extract_pauli_terms(sub))
        return out

    # SProd: has .scalar and .base
    if cls_name == "SProd" and hasattr(obs, "scalar") and hasattr(obs, "base"):
        sf = _scalar(obs.scalar)
        return [(sf * sc, mapping) for sc, mapping in _extract_pauli_terms(obs.base)]

    # Prod / Tensor: has .operands or .obs
    if cls_name in ("Prod", "Tensor") and (hasattr(obs, "operands") or hasattr(obs, "obs")):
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
    if n == 0:
        # Pure scalar identity term.
        return PauliSum([("I", sum(c for c, _ in terms))])
    wire_map = {w: i for i, w in enumerate(wire_order)}
    ketrs_terms: list[tuple[str, float]] = []
    for coeff, mapping in terms:
        chars = ["I"] * n
        for w, ch in mapping.items():
            if w not in wire_map:
                raise ValueError(f"wire {w!r} not in wire mapping {wire_order!r}")
            chars[n - 1 - wire_map[w]] = ch
        ketrs_terms.append(("".join(chars), coeff))
    return PauliSum(ketrs_terms)


__all__ = ["from_pennylane", "pauli_sum_from_pennylane"]
