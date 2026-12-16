"""Type stubs for the compiled `ketrs._ketrs` Rust extension module."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

__version__: str

DType = Literal["complex", "complex128", "real", "float64", "complex64", "float32"]
ResolvedDType = Literal["complex128", "float64", "complex64", "float32"]
GpuDType = DType
ResolvedGpuDType = ResolvedDType
Angle = float | Parameter
Encoding = Literal["binary", "gray"]
Observable = PauliSum | SparseOperator | Operator | MPO | str | Sequence[tuple[str, float]]
Matrix2 = Sequence[Sequence[complex]]
Matrix4 = Sequence[Sequence[complex]]
ClassicalExpr = tuple[Any, ...]
BasisState = str | int | Sequence[int]
BondSectors = list[tuple[list[int], int]]

class Parameter:
    """A circuit parameter, or an affine combination `Σ scale_i * theta_i + offset`.

    Created via `Circuit.parameter()` or `Circuit.parameters()` and usable as any
    rotation angle, including multi-parameter expressions such as `2 * a - 0.5 * b + 0.1`.
    """

    @property
    def index(self) -> int:
        """Position of this parameter's value in `Circuit.bind` (single-parameter expressions only)."""
        ...

    @property
    def scale(self) -> float:
        """Linear scale factor multiplying the underlying parameter (single-parameter expressions only)."""
        ...

    @property
    def offset(self) -> float:
        """Constant angular offset added to the linear expression."""
        ...

    @property
    def terms(self) -> list[tuple[int, float]]:
        """All `(parameter_index, scale)` terms sorted by parameter index."""
        ...

    def __mul__(self, k: float) -> Parameter: ...
    def __rmul__(self, k: float) -> Parameter: ...
    def __truediv__(self, k: float) -> Parameter: ...
    def __add__(self, other: float | Parameter) -> Parameter: ...
    def __radd__(self, other: float | Parameter) -> Parameter: ...
    def __sub__(self, other: float | Parameter) -> Parameter: ...
    def __rsub__(self, other: float | Parameter) -> Parameter: ...
    def __neg__(self) -> Parameter: ...
    def __repr__(self) -> str: ...

class ResourceEstimate:
    """Fault-tolerant (Clifford+T) resource estimate for a `Circuit`."""

    @property
    def logical_qubits(self) -> int: ...
    @property
    def t_count(self) -> int: ...
    @property
    def t_depth(self) -> int: ...
    @property
    def toffoli_count(self) -> int: ...
    @property
    def clifford_count(self) -> int: ...
    @property
    def rotation_count(self) -> int: ...
    @property
    def measurement_count(self) -> int: ...
    @property
    def reset_count(self) -> int: ...
    @property
    def total_gates(self) -> int: ...
    @property
    def gate_counts(self) -> dict[str, int]: ...
    @property
    def eps(self) -> float: ...
    def __repr__(self) -> str: ...

class Circuit:
    """A quantum circuit on qubits (`d = 2`, default) or mixed-dimension qudits (`dims`).

    Builder methods mutate the circuit in place and return `self`, so gate calls
    can be chained: `Circuit(2).h(0).cx(0, 1)` or `Circuit([2, 3, 4]).h(0).cx(0, 1)`.
    """

    @overload
    def __init__(self, n_qubits: int, n_clbits: int = 0) -> None: ...
    @overload
    def __init__(self, n_qubits: Sequence[int], n_clbits: int = 0) -> None: ...
    @overload
    def __init__(self, *, dims: Sequence[int], n_clbits: int = 0) -> None: ...
    @staticmethod
    def from_dims(dims: Sequence[int], n_clbits: int = 0) -> Circuit:
        """Create an empty mixed-dimension circuit with per-site local dimensions `dims`."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of sites (qubits or qudits) in the circuit."""
        ...

    @property
    def n_sites(self) -> int:
        """Number of sites (alias of `n_qubits`)."""
        ...

    @property
    def dims(self) -> list[int]:
        """Per-site local Hilbert-space dimensions `[d_0, d_1, ...]`."""
        ...

    @property
    def is_qubit(self) -> bool:
        """Whether every site in the circuit is a qubit (`d = 2`)."""
        ...

    def qubit_layout(self) -> list[list[int]]:
        """Qubit indices assigned to each site by `to_qubit_circuit()`."""
        ...

    def to_qubit_circuit(self, encoding: Encoding = "binary") -> Circuit:
        """Compile this circuit into an exact pure-qubit (`d = 2`) `Circuit` via `"binary"` or `"gray"` encoding."""
        ...

    def copy(self) -> Circuit: ...
    def __copy__(self) -> Circuit: ...
    def __deepcopy__(self, memo: Any) -> Circuit: ...

    @property
    def n_clbits(self) -> int:
        """Number of classical bits in the circuit."""
        ...

    @property
    def is_unitary(self) -> bool:
        """Whether the circuit contains only unitary gates (no measurement, reset, or control flow)."""
        ...

    @property
    def global_phase(self) -> float:
        """Global phase angle in radians."""
        ...

    @global_phase.setter
    def global_phase(self, phase: float) -> None: ...
    @property
    def n_parameters(self) -> int:
        """Number of circuit parameters; `bind` expects this many values."""
        ...

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...

    # Parameters & circuit-level transforms
    def parameter(self) -> Parameter:
        """Create a new parameter usable as any rotation angle."""
        ...

    def parameters(self, n: int) -> list[Parameter]:
        """Create `n` new circuit parameters."""
        ...

    def bind(self, values: Sequence[float]) -> Circuit:
        """Return a new circuit with every parameter replaced by its numerical value."""
        ...

    def inverse(self) -> Circuit:
        """Return the adjoint (inverse) circuit."""
        ...

    def control(self, controls: Sequence[int]) -> Circuit:
        """Return this circuit controlled on all qubits in `controls` being `|1⟩`.

        Parameters carry over to the controlled circuit.
        """
        ...

    def extend(self, other: Circuit) -> Circuit:
        """Append every operation of `other` (which must have the same width)."""
        ...

    # Inspection, optimization & QASM export
    def depth(self, two_qubit_only: bool = False) -> int:
        """Longest path through operations sharing qubits.

        With `two_qubit_only=True`, counts only multi-qubit operations
        (equivalent to `two_qubit_depth()`).
        """
        ...

    def two_qubit_depth(self) -> int:
        """Circuit depth counting only multi-qubit operations.

        Single-qubit gates contribute 0; undecomposed weight-`w` Pauli rotations
        contribute their CNOT-ladder depth `2 * (w - 1)`.
        """
        ...

    def gate_counts(self) -> dict[str, int]:
        """Gate and instruction counts keyed by lowercase name (e.g. `"cx"`, `"rz"`)."""
        ...

    def repeat(self, count: int) -> Circuit:
        """Repeat this unitary circuit `count` times in O(1) memory."""
        ...

    def __mul__(self, count: int) -> Circuit: ...
    def __rmul__(self, count: int) -> Circuit: ...
    def __pow__(self, count: int, modulo: None = None) -> Circuit: ...

    def flatten(self) -> Circuit:
        """Expand any internal compressed repeat blocks into a flat circuit."""
        ...

    def estimate_resources(self, eps: float = 1e-10) -> ResourceEstimate:
        """Estimate fault-tolerant Clifford+T resources without simulating or flattening."""
        ...

    def optimize(
        self,
        level: int = 2,
        basis: Literal["native", "cx", "clifford+t", "clifford_t"] = "native",
        tolerance: float = 1e-12,
        remove_diagonal_before_measure: bool = True,
        preserve_real: bool | None = None,
        eps: float = 1e-6,
    ) -> Circuit:
        """Return an optimized equivalent circuit.

        Args:
            level: Optimization level from `0` (no-op) to `3` (heavy).
                `1` removes identities and consolidates 1-qubit runs;
                `2` (default) adds commutation cancellation, Clifford/swap rewrites,
                exact 2-qubit KAK synthesis, and smart Pauli-gadget lowering under `basis="cx"`;
                `3` adds multi-qubit Clifford/Pauli propagation, Pauli-rotation conjugation,
                and GF(2) CNOT subcircuit optimization.
            basis: `"native"` (default, ketrs's full standard gate set), `"cx"`
                (lowers two-qubit gates and Pauli rotations to `{CX, 1q}`), or
                `"clifford+t"` (synthesizes into `{H, S, Sdg, T, Tdg, X, Y, Z, CX}`
                to per-rotation operator-norm precision `eps`).
            tolerance: Numerical tolerance for equivalence checks.
            remove_diagonal_before_measure: Remove diagonal gates immediately preceding
                measurement or reset at `level >= 2`.
            preserve_real: Keep real circuits compatible with `dtype="real"`.
                `None` (default) preserves realness under `basis="native"` and allows
                general complex `{U, CX}` synthesis under `basis="cx"`.
            eps: Target per-gate operator-norm accuracy in `[1e-10, 0.5]` when
                `basis="clifford+t"`. Uses pure-Rust Ross–Selinger `gridsynth`
                (`~3.02 · log₂(1/eps)` T gates per axial rotation, matching
                `estimate_resources()`), with a lazily initialized Solovay–Kitaev
                fallback.
        """
        ...

    def to_qasm(self) -> str:
        """Export the circuit as an OpenQASM 3 program readable by `from_qasm` and Qiskit."""
        ...

    # Single-qubit gates
    def h(self, qubit: int) -> Circuit:
        """Hadamard gate on `qubit`."""
        ...

    def x(self, qubit: int) -> Circuit:
        """Pauli-X gate on `qubit`."""
        ...

    def y(self, qubit: int) -> Circuit:
        """Pauli-Y gate on `qubit`."""
        ...

    def z(self, qubit: int) -> Circuit:
        """Pauli-Z gate on `qubit`."""
        ...

    def s(self, qubit: int) -> Circuit:
        """Phase gate `S = diag(1, i)` on `qubit`."""
        ...

    def sdg(self, qubit: int) -> Circuit:
        """Inverse phase gate `S†` on `qubit`."""
        ...

    def t(self, qubit: int) -> Circuit:
        """`T = diag(1, exp(iπ/4))` gate on `qubit`."""
        ...

    def tdg(self, qubit: int) -> Circuit:
        """Inverse `T†` gate on `qubit`."""
        ...

    def rx(self, theta: Angle, qubit: int) -> Circuit:
        """Rotation `exp(-i θ/2 · X)` on `qubit`."""
        ...

    def ry(self, theta: Angle, qubit: int) -> Circuit:
        """Rotation `exp(-i θ/2 · Y)` on `qubit`."""
        ...

    def rz(self, theta: Angle, qubit: int) -> Circuit:
        """Rotation `exp(-i θ/2 · Z)` on `qubit`."""
        ...

    def p(self, lam: Angle, qubit: int) -> Circuit:
        """Phase gate `diag(1, exp(i λ))` on `qubit`."""
        ...

    def u(self, theta: float, phi: float, lam: float, qubit: int) -> Circuit:
        """General single-qubit `U(θ, φ, λ)` gate (Qiskit convention) on `qubit`."""
        ...

    def unitary(self, matrix: Matrix2, qubit: int) -> Circuit:
        """Arbitrary single-qubit unitary given as a 2×2 nested sequence."""
        ...

    # Two-qubit and multi-qubit gates
    def cx(self, control: int, target: int) -> Circuit:
        """Controlled-X (CNOT) gate."""
        ...

    def cy(self, control: int, target: int) -> Circuit:
        """Controlled-Y gate."""
        ...

    def cz(self, control: int, target: int) -> Circuit:
        """Controlled-Z gate."""
        ...

    def cp(self, lam: Angle, control: int, target: int) -> Circuit:
        """Controlled phase gate `diag(1, 1, 1, exp(i λ))`."""
        ...

    def crx(self, theta: Angle, control: int, target: int) -> Circuit:
        """Controlled `Rx(θ)` gate."""
        ...

    def cry(self, theta: Angle, control: int, target: int) -> Circuit:
        """Controlled `Ry(θ)` gate."""
        ...

    def crz(self, theta: Angle, control: int, target: int) -> Circuit:
        """Controlled `Rz(θ)` gate."""
        ...

    def cunitary(self, matrix: Matrix2, control: int, target: int) -> Circuit:
        """Controlled arbitrary single-qubit unitary."""
        ...

    def swap(self, a: int, b: int) -> Circuit:
        """SWAP gate between qubits `a` and `b`."""
        ...

    def ccx(self, control1: int, control2: int, target: int) -> Circuit:
        """Toffoli (CCX) gate: `X` on `target` when both controls are `|1⟩`."""
        ...

    def mcx(self, controls: Sequence[int], target: int) -> Circuit:
        """Multi-controlled `X` on `target` when every qubit in `controls` is `|1⟩`."""
        ...

    def multi_controlled(
        self, matrix: Matrix2, controls: Sequence[int], target: int
    ) -> Circuit:
        """Arbitrary single-qubit unitary on `target` controlled on all `controls` being `|1⟩`."""
        ...

    def cswap(
        self, control: int | Sequence[int], a: int, b: int
    ) -> Circuit:
        """Controlled-SWAP (Fredkin): swap `a` and `b` when `control` (one or more qubits) is `|1⟩`."""
        ...

    def pauli_rotation(
        self, theta: Angle, label: str, qubits: Sequence[int] | None = None
    ) -> Circuit:
        """Pauli rotation `exp(-i θ/2 · P)` applied in one pass.

        Without `qubits`, character `k` from the right of `label` acts on qubit `k`;
        otherwise it acts on `qubits[k]`.
        """
        ...

    def rxx(self, theta: Angle, a: int, b: int) -> Circuit:
        """Two-qubit rotation `exp(-i θ/2 · X⊗X)`."""
        ...

    def ryy(self, theta: Angle, a: int, b: int) -> Circuit:
        """Two-qubit rotation `exp(-i θ/2 · Y⊗Y)`."""
        ...

    def rzz(self, theta: Angle, a: int, b: int) -> Circuit:
        """Two-qubit rotation `exp(-i θ/2 · Z⊗Z)`."""
        ...

    def rzx(self, theta: Angle, a: int, b: int) -> Circuit:
        """Two-qubit rotation `exp(-i θ/2 · Z_a X_b)`, matching Qiskit's `rzx(θ, a, b)`."""
        ...

    def pauli_evolution(
        self,
        hamiltonian: Observable,
        time: float,
        steps: int = 1,
        order: int = 1,
    ) -> Circuit:
        """Append `steps` repetitions of an order-`order` Trotter–Suzuki formula for `exp(-iHt)`.

        Supports order 1 (Lie–Trotter), order 2 (symmetric Strang), and any higher even order
        via Suzuki's recursion.
        """
        ...

    def unitary2(self, matrix: Matrix4, q0: int, q1: int) -> Circuit:
        """Arbitrary two-qubit unitary with basis index `2 * b(q1) + b(q0)` (Qiskit convention)."""
        ...

    # General mixed-dimension qudit gates & continuous-time MPO evolution
    def shift(self, site: int, k: int = 1) -> Circuit:
        """Generalized Pauli-X / cyclic shift `X^k |j⟩ = |(j + k) mod d⟩`."""
        ...

    def clock(self, site: int, k: int = 1) -> Circuit:
        """Generalized Pauli-Z / clock `Z^k |j⟩ = exp(2πi k j / d) |j⟩`."""
        ...

    def dft(self, site: int) -> Circuit:
        """Single-site discrete Fourier transform (reduces to Hadamard for `d = 2`)."""
        ...

    def cshift(self, control: int, target: int, k: int = 1) -> Circuit:
        """Generalized controlled shift `|c, t⟩ → |c, (t + k·c) mod d_t⟩`."""
        ...

    def cphase(self, lam: Angle, control: int, target: int) -> Circuit:
        """Alias for `cp(lam, control, target)`."""
        ...

    def set_basis(self, indices: Sequence[int]) -> Circuit:
        """Prepare computational basis state `|indices[0], …, indices[n-1]⟩` from `|0…0⟩`."""
        ...

    def two_site_unitary(self, matrix: NDArray[Any] | Sequence[Sequence[complex]], a: int, b: int) -> Circuit:
        """Arbitrary two-site unitary on `(a, b)` of shape `(d_a * d_b, d_a * d_b)` in `|p_a, p_b⟩` order."""
        ...

    def evolve(self, mpo: MPO | Operator, time: float, steps: int | None = None) -> Circuit:
        """Continuous-time Hamiltonian evolution `exp(-i H time)` under `mpo` or `Operator`."""
        ...

    def trotter_evolution(
        self,
        operator: Observable,
        time: float,
        steps: int = 1,
        order: int = 2,
    ) -> Circuit:
        """Append a Trotter–Suzuki product formula for `exp(-i operator * time)` (1- and 2-site terms)."""
        ...

    # Measurement, reset & classical control flow
    def measure(self, qubit: int, clbit: int) -> Circuit:
        """Measure `qubit` in the Z basis into classical bit `clbit`."""
        ...

    def measure_all(self) -> Circuit:
        """Measure every qubit `q` into classical bit `q`, adding classical bits if needed."""
        ...

    def reset(self, qubit: int) -> Circuit:
        """Measure `qubit` and reset it to `|0⟩`."""
        ...

    def if_test(
        self,
        clbits: int | Sequence[int],
        value: int,
        then: Circuit,
        otherwise: Circuit | None = None,
    ) -> Circuit:
        """Run `then` if `clbits` (least significant bit first) equal `value`, else `otherwise`."""
        ...

    def if_expr(
        self,
        condition: ClassicalExpr,
        then: Circuit,
        otherwise: Circuit | None = None,
    ) -> Circuit:
        """Run `then` if the classical expression `condition` is nonzero, else `otherwise`.

        Expressions are nested tuples: `("bit", c)`, `("register", [c0, c1, ...])`,
        `("value", v)`, `("not", e)`, `("bit_not", e, width)`, and `(op, a, b)` for
        `op` in `and`, `or`, `bit_and`, `bit_or`, `bit_xor`, `==`, `!=`,
        `<`, `<=`, `>`, `>=`.
        """
        ...

    def assign(self, clbit: int, value: ClassicalExpr) -> Circuit:
        """Set classical bit `clbit` to whether `value` (see `if_expr`) is nonzero."""
        ...

    def while_loop(self, condition: ClassicalExpr, body: Circuit) -> Circuit:
        """Run `body` while `condition` (see `if_expr`) is nonzero, testing before each pass."""
        ...

    def for_loop(self, passes: Sequence[Circuit]) -> Circuit:
        """Run each circuit of `passes` in turn, supporting `break_loop` and `continue_loop`."""
        ...

    def break_loop(self) -> Circuit:
        """Exit the innermost enclosing loop."""
        ...

    def continue_loop(self) -> Circuit:
        """Skip to the next iteration of the innermost enclosing loop."""
        ...

class PauliSum:
    """A real linear combination of Pauli strings, such as a Hermitian Hamiltonian."""

    def __init__(self, terms: Sequence[tuple[str, float]]) -> None:
        """Build from `(label, coefficient)` pairs. The rightmost character is qubit 0."""
        ...

    @property
    def n_qubits(self) -> int:
        """One more than the highest qubit index acted on by any term."""
        ...

    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
    def to_list(self, n_qubits: int | None = None) -> list[tuple[str, float]]:
        """Return `(label, coefficient)` pairs padded to `n_qubits` characters."""
        ...

    def simplify(self, tolerance: float = 0.0) -> PauliSum:
        """Merge repeated Pauli strings and drop terms with `|coefficient| <= tolerance`."""
        ...

    def coefficient_norm(self) -> float:
        """Return `sum(|c_k|)`, an upper bound on the spectral norm."""
        ...

class SparseOperator:
    """A Hermitian operator stored as a CSR sparse matrix in the computational basis.

    Accepted by `Statevector.expectation`, `Statevector.apply_operator`,
    and `Statevector.evolve` in place of a `PauliSum`.
    """

    def __init__(
        self,
        n_qubits: int,
        indptr: NDArray[np.int64],
        indices: NDArray[np.int64],
        data: NDArray[np.complex128],
    ) -> None:
        """Build from CSR arrays on `n_qubits` qubits. Raises `ValueError` if not Hermitian."""
        ...

    @staticmethod
    def from_scipy(matrix: Any) -> SparseOperator:
        """Build from any SciPy sparse matrix/array (anything with `tocsr()`) or 2-D NumPy array."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of qubits the operator acts on."""
        ...

    @property
    def nnz(self) -> int:
        """Number of stored nonzero entries."""
        ...

    def is_real(self) -> bool:
        """Whether every stored entry has zero imaginary part."""
        ...

    def __repr__(self) -> str: ...

class Statevector:
    """Unified exact pure state on `n` qubits (`d = 2`, default) or mixed-dimension qudits (`dims`).

    Site 0 is the least significant digit of a basis-state index (matching Qiskit).
    Pure-qubit states run on the SIMD-optimised `d = 2` kernels; mixed-dimension
    states run natively on the mixed-radix kernel with automatic real `float64` fast-path.
    """

    @overload
    def __init__(
        self, n_qubits: int, seed: int | None = None, dtype: DType = "complex"
    ) -> None: ...
    @overload
    def __init__(
        self, n_qubits: Sequence[int], seed: int | None = None, dtype: DType = "complex"
    ) -> None: ...
    @overload
    def __init__(
        self, *, dims: Sequence[int], seed: int | None = None, dtype: DType = "complex"
    ) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: Circuit,
        seed: int | None = None,
        dtype: DType = "complex",
        noise: NoiseModel | None = None,
    ) -> Statevector:
        """Run `circuit` starting from `|0…0⟩`, optionally following a noisy trajectory."""
        ...

    @staticmethod
    def product_state(
        dims: Sequence[int], indices: Sequence[int], seed: int | None = None
    ) -> Statevector:
        """Computational-basis product state `|indices[0], …, indices[n-1]⟩` for arbitrary `dims`."""
        ...

    @staticmethod
    def from_amplitudes(
        amplitudes: NDArray[Any] | Sequence[complex],
        seed: int | None = None,
        dims: Sequence[int] | None = None,
    ) -> Statevector:
        """Wrap a 1-D amplitude array (power-of-two qubit state if `dims=None`, else mixed-dimension)."""
        ...

    @staticmethod
    def ground_state(
        operator: Observable,
        tol: float = 1e-12,
        max_iterations: int = 500,
        seed: int = 0,
    ) -> tuple[float, Statevector]:
        """Exact ground state `(energy, Statevector)` of an observable via matrix-free Lanczos."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of sites (qubits or qudits)."""
        ...

    @property
    def n_sites(self) -> int:
        """Number of sites (alias of `n_qubits`)."""
        ...

    @property
    def dims(self) -> list[int]:
        """Per-site local Hilbert-space dimensions `[d_0, d_1, ...]`."""
        ...

    @property
    def is_real(self) -> bool:
        """Whether amplitudes are currently stored in real floating-point form."""
        ...

    @property
    def dtype(self) -> ResolvedDType:
        """Amplitude storage dtype: `"complex128"`, `"float64"`, `"complex64"`, or `"float32"`."""
        ...

    def __repr__(self) -> str: ...
    def __copy__(self) -> Statevector: ...
    def __deepcopy__(self, memo: Any) -> Statevector: ...
    def copy(self, seed: int | None = None) -> Statevector: ...
    def run(
        self, circuit: Circuit, noise: NoiseModel | None = None
    ) -> list[int] | None:
        """Apply `circuit` in place.

        For a unitary circuit without `noise`, returns `None`. For a circuit with
        measurements, resets, or classical control, follows one random trajectory and
        returns its classical outcomes. With `noise`, runs a noisy qubit trajectory.
        """
        ...

    def sample_circuit(
        self,
        circuit: Circuit,
        shots: int,
        noise: NoiseModel | None = None,
        seed: int | None = None,
    ) -> dict[Any, int]:
        """Run `circuit` `shots` times from this state (unchanged) and count classical outcomes.

        Returns `dict[str, int]` (bitstrings) for qubit states and `dict[tuple[int, ...], int]`
        for mixed-dimension states.
        """
        ...

    def amplitudes(self) -> NDArray[Any]:
        """Return a copy of the statevector amplitudes as a 1-D NumPy array."""
        ...

    def probabilities(self) -> NDArray[np.float64]:
        """Measurement probability of every computational basis state."""
        ...

    def local_probabilities(self) -> list[NDArray[np.float64]]:
        """Exact single-site diagonal probabilities `p_i(s)` at every site."""
        ...

    def norm(self) -> float: ...
    def norm_sqr(self) -> float: ...
    def inner(self, other: Statevector) -> complex:
        """Inner product `⟨self|other⟩`."""
        ...

    @overload
    def expectation(self, observable: Observable) -> float: ...
    @overload
    def expectation(self, observable: Sequence[Observable]) -> NDArray[np.float64]: ...

    @overload
    def expectation_complex(self, observable: Observable) -> complex: ...
    @overload
    def expectation_complex(self, observable: Sequence[Observable]) -> NDArray[np.complex128]: ...

    def apply_operator(self, operator: Observable) -> Statevector:
        """Apply any linear operator (`PauliSum`, `SparseOperator`, `Operator`, `MPO`) to this state."""
        ...

    def evolve(self, hamiltonian: Observable, time: float) -> None:
        """Evolve in place by exact `exp(-iHt)` via matrix-free Krylov time-stepping."""
        ...

    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[float],
        observable: Observable,
    ) -> tuple[float, NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[float],
        observable: Sequence[Observable],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[Sequence[float]],
        observable: Observable | Sequence[Observable],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: NDArray[Any],
        observable: Observable | Sequence[Observable],
    ) -> tuple[float | NDArray[np.float64], NDArray[np.float64]]: ...

    @staticmethod
    def adjoint_gradient(
        circuit: Circuit,
        parameters: Sequence[float],
        final_state: Statevector,
        cotangent: Statevector,
    ) -> NDArray[np.float64]:
        """Compute `dL/dθ = 2 Re⟨λ|∂ψ/∂θ⟩` for any real loss `L` of `circuit`'s output."""
        ...

    def probability_one(self, qubit: int) -> float:
        """Probability that measuring `qubit` yields `1`."""
        ...

    def sample(self, shots: int, seed: int | None = None) -> NDArray[Any]:
        """Draw `shots` samples (1-D indices for qubit states, 2-D `(shots, n_sites)` for qudits)."""
        ...

    def sample_counts(self, shots: int, seed: int | None = None) -> dict[Any, int]:
        """Sample `shots` outcomes without modifying the state."""
        ...

    def measure(self, qubit: int, seed: int | None = None) -> int:
        """Projectively measure `qubit`/site, collapsing the state. Returns `0..d-1`."""
        ...

    def measure_all(self, seed: int | None = None) -> int:
        """Measure every site, collapsing to a basis state. Returns its little-endian index."""
        ...

    def reset(self, qubit: int, seed: int | None = None) -> None:
        """Measure `qubit`/site and reset it to `|0⟩`."""
        ...

    def apply_channel(
        self,
        channel: Channel | Sequence[NDArray[Any]],
        qubits: int | Sequence[int],
    ) -> int:
        """Apply one stochastic quantum jump from a `Channel` (qubit states) or single-site `d × d` Kraus matrices. Returns jump index."""
        ...

class StabilizerState:
    """Bit-packed stabilizer (Clifford) quantum state simulator.

    Scales to thousands of qubits (`O(n^2)` bits, `O(n / 64)` word ops per
    Clifford gate), with 256-shot SIMD Pauli-frame sampling for static noisy
    Clifford circuits.
    """

    def __init__(self, n_qubits: int, seed: int | None = None) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: Circuit,
        seed: int | None = None,
        noise: NoiseModel | None = None,
    ) -> StabilizerState: ...
    @property
    def n_qubits(self) -> int: ...
    def copy(self, seed: int | None = None) -> StabilizerState: ...
    def __copy__(self) -> StabilizerState: ...
    def __deepcopy__(self, memo: object) -> StabilizerState: ...
    def run(
        self,
        circuit: Circuit,
        noise: NoiseModel | None = None,
    ) -> list[int] | None: ...
    def measure(self, qubit: int, seed: int | None = None) -> int: ...
    def reset(self, qubit: int, seed: int | None = None) -> None: ...
    def probability_one(self, qubit: int) -> float: ...
    @overload
    def expectation(self, observable: Observable) -> float: ...
    @overload
    def expectation(self, observable: Sequence[Observable]) -> NDArray[np.float64]: ...
    def stabilizers(self) -> list[str]: ...
    def destabilizers(self) -> list[str]: ...
    def to_statevector(self) -> Statevector: ...
    def sample(self, shots: int, seed: int | None = None) -> NDArray[np.uint64]: ...
    def sample_counts(self, shots: int, seed: int | None = None) -> dict[str, int]: ...
    def sample_circuit(
        self,
        circuit: Circuit,
        shots: int,
        noise: NoiseModel | None = None,
        seed: int | None = None,
    ) -> dict[str, int]: ...
    def __repr__(self) -> str: ...

class Eigenstate:
    """An eigenpair returned by `lowest_eigenstates`."""

    @property
    def energy(self) -> float:
        """Eigenvalue computed as the Rayleigh quotient `⟨x|H|x⟩`."""
        ...

    @property
    def state(self) -> Statevector | SectorStatevector:
        """Normalised eigenvector (a `SectorStatevector` when solved in a sector)."""
        ...

    @property
    def residual(self) -> float:
        """Direct residual norm `‖Hx - Ex‖`."""
        ...

    def __repr__(self) -> str: ...

class SectorBasis:
    """Computational basis states constrained to fixed Hamming weights.

    For each `(qubits, weight)` pair in `constraints`, exactly `weight` qubits
    among `qubits` are in `|1⟩`; unconstrained qubits may be `0` or `1`.
    For example, `SectorBasis(8, [(range(8), 4)])` is half filling on 8 sites.
    """

    def __init__(
        self, n_qubits: int, constraints: Sequence[tuple[Iterable[int], int]]
    ) -> None: ...
    @property
    def n_qubits(self) -> int:
        """Total number of qubits."""
        ...

    @property
    def dim(self) -> int:
        """Number of basis states in the symmetry sector."""
        ...

    def __len__(self) -> int: ...
    def __contains__(self, state: int) -> bool: ...
    def __repr__(self) -> str: ...
    def index(self, state: int) -> int | None:
        """Position of computational basis state `state` within the sector, or `None`."""
        ...

    def state(self, position: int) -> int:
        """Computational basis state integer at `position` in sector order."""
        ...

    def states(self) -> NDArray[np.uintp]:
        """All computational basis state integers in the sector, in order."""
        ...

class SectorStatevector:
    """A statevector restricted to a `SectorBasis` symmetry subspace.

    Stores only one amplitude per sector basis state. Circuits and Hamiltonians must
    conserve the sector; anything that would leave it raises `ValueError` without
    modifying the state.
    """

    def __init__(
        self,
        basis: SectorBasis,
        state: int,
        seed: int | None = None,
        dtype: DType = "complex",
    ) -> None:
        """Initialise to computational basis state `state` (which must belong to `basis`)."""
        ...

    @staticmethod
    def from_circuit(
        circuit: Circuit,
        basis: SectorBasis,
        state: int,
        seed: int | None = None,
        dtype: DType = "complex",
        encoding: Encoding | None = None,
    ) -> SectorStatevector:
        """Run a sector-conserving `circuit` from basis state `state` inside `basis`."""
        ...

    @staticmethod
    def from_dense(
        basis: SectorBasis, state: Statevector, seed: int | None = None
    ) -> SectorStatevector:
        """Extract the components of a full `Statevector` lying in `basis` (unrenormalised)."""
        ...

    @property
    def n_qubits(self) -> int:
        """Total number of qubits."""
        ...

    @property
    def dim(self) -> int:
        """Number of stored amplitudes (sector dimension)."""
        ...

    @property
    def dtype(self) -> ResolvedDType:
        """Amplitude storage dtype."""
        ...

    @property
    def basis(self) -> SectorBasis:
        """The `SectorBasis` defining this sector."""
        ...

    def __repr__(self) -> str: ...
    def copy(self, seed: int | None = None) -> SectorStatevector:
        """Return an independent copy of this sector statevector."""
        ...

    def __copy__(self) -> SectorStatevector: ...
    def __deepcopy__(self, memo: object) -> SectorStatevector: ...

    def norm_sqr(self) -> float:
        """Return `⟨ψ|ψ⟩`."""
        ...

    def run(self, circuit: Circuit) -> None:
        """Apply a sector-conserving `circuit` in place."""
        ...

    def amplitudes(self) -> NDArray[Any]:
        """Amplitudes in sector order (matching `SectorBasis.states`)."""
        ...

    def probabilities(self) -> NDArray[np.float64]:
        """Probabilities of each sector basis state, in sector order."""
        ...

    def to_dense(self) -> Statevector:
        """Expand to a full `Statevector`."""
        ...

    def inner(self, other: SectorStatevector) -> complex:
        """Inner product `⟨self|other⟩` (same sector and dtype required)."""
        ...

    @overload
    def expectation(self, observable: Observable) -> float: ...
    @overload
    def expectation(self, observable: Sequence[Observable]) -> NDArray[np.float64]: ...

    def apply_operator(self, operator: Observable) -> SectorStatevector:
        """Apply a sector-conserving linear operator to this state, returning `H|ψ⟩`."""
        ...

    def evolve(self, hamiltonian: Observable, time: float) -> None:
        """Evolve in place by exact `exp(-iHt)` within the sector (requires a complex dtype)."""
        ...

    def sample(self, shots: int, seed: int | None = None) -> NDArray[np.uintp]:
        """Draw `shots` full computational basis-state indices."""
        ...

    def sample_counts(self, shots: int, seed: int | None = None) -> dict[str, int]:
        """Sample `shots` bitstrings (qubit 0 rightmost)."""
        ...

class Channel:
    """A completely positive trace-preserving quantum channel given by Kraus operators."""

    @staticmethod
    def from_kraus(kraus: Sequence[NDArray[np.complex128]]) -> Channel:
        """Build a channel from square complex Kraus arrays satisfying `sum(K† K) = I`."""
        ...

    @staticmethod
    def depolarizing(p: float, n_qubits: int = 1) -> Channel:
        """Depolarizing noise `ρ -> (1 - p) ρ + p · I / 2^n` (matches Qiskit Aer)."""
        ...

    @staticmethod
    def pauli(n_qubits: int, terms: Sequence[tuple[str, float]]) -> Channel:
        """Mixture of Pauli strings `[(label, prob), ...]`; identity gets the remaining weight."""
        ...

    @staticmethod
    def bit_flip(p: float) -> Channel:
        """Single-qubit bit-flip channel (`X` with probability `p`)."""
        ...

    @staticmethod
    def phase_flip(p: float) -> Channel:
        """Single-qubit phase-flip channel (`Z` with probability `p`)."""
        ...

    @staticmethod
    def amplitude_damping(gamma: float) -> Channel:
        """Amplitude damping: `|1⟩` decays to `|0⟩` with probability `gamma`."""
        ...

    @staticmethod
    def phase_damping(lam: float) -> Channel:
        """Phase damping: off-diagonal elements shrink by `sqrt(1 - lam)`."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of qubits this channel acts on."""
        ...

    def kraus(self) -> list[NDArray[np.complex128]]:
        """Return the Kraus operators as 2-D complex NumPy arrays."""
        ...

    def __repr__(self) -> str: ...

class NoiseModel:
    """Per-gate and readout noise model for `DensityMatrix` and noisy `Statevector` trajectories.

    Args:
        one_qubit: 1-qubit `Channel` applied after every single-qubit gate (and
            to each qubit of gates without a matching `two_qubit` channel).
        two_qubit: 2-qubit `Channel` applied after every two-qubit gate.
        readout: `(p10, p01)`: probabilities of recording `1` given true outcome `0`,
            and recording `0` given true outcome `1`. Applied by statevector trajectories.
    """

    def __init__(
        self,
        one_qubit: Channel | None = None,
        two_qubit: Channel | None = None,
        readout: tuple[float, float] | None = None,
    ) -> None: ...

class DensityMatrix:
    """Exact mixed-state density matrix on `n_qubits` qubits."""

    def __init__(self, n_qubits: int, seed: int | None = None) -> None:
        """Initialise to `|0…0⟩⟨0…0|`."""
        ...

    @staticmethod
    def from_circuit(
        circuit: Circuit,
        seed: int | None = None,
        noise: NoiseModel | None = None,
        encoding: Encoding | None = None,
    ) -> DensityMatrix:
        """Run `circuit` on `|0…0⟩⟨0…0|`, optionally applying `noise` after every gate."""
        ...

    @staticmethod
    def from_statevector(
        state: Statevector, seed: int | None = None
    ) -> DensityMatrix:
        """Build `|ψ⟩⟨ψ|` from a `complex128` `Statevector`."""
        ...

    @staticmethod
    def from_matrix(
        matrix: NDArray[np.complex128], seed: int | None = None
    ) -> DensityMatrix:
        """Build from a square complex NumPy array of power-of-two dimension."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of qubits."""
        ...

    def __repr__(self) -> str: ...
    def copy(self, seed: int | None = None) -> DensityMatrix:
        """Return an independent copy of this density matrix."""
        ...

    def __copy__(self) -> DensityMatrix: ...
    def __deepcopy__(self, memo: object) -> DensityMatrix: ...

    def run(
        self, circuit: Circuit, noise: NoiseModel | None = None
    ) -> list[int] | None:
        """Apply `circuit` (`ρ -> U ρ U†`), optionally with `noise`. Returns classical bits if non-unitary, else `None`."""
        ...

    def sample_circuit(
        self,
        circuit: Circuit,
        shots: int,
        noise: NoiseModel | None = None,
        seed: int | None = None,
    ) -> dict[str, int]:
        """Run `circuit` `shots` times from this density matrix (unchanged), optionally with `noise`, and return bitstring counts."""
        ...

    def apply_channel(self, channel: Channel, qubits: Sequence[int]) -> None:
        """Apply a Kraus `Channel` to `qubits`."""
        ...

    def to_matrix(self) -> NDArray[np.complex128]:
        """Return the density matrix as a 2-D complex NumPy array."""
        ...

    def probabilities(self) -> NDArray[np.float64]:
        """Diagonal measurement probabilities of every basis state."""
        ...

    @overload
    def expectation(self, observable: Observable) -> float: ...
    @overload
    def expectation(self, observable: Sequence[Observable]) -> NDArray[np.float64]: ...

    def trace(self) -> float:
        """Return `Tr(ρ)`."""
        ...

    def purity(self) -> float:
        """Return `Tr(ρ²)`."""
        ...

    def fidelity(self, state: Statevector) -> float:
        """Return `⟨ψ|ρ|ψ⟩` against a pure `complex128` `Statevector`."""
        ...

    def probability_one(self, qubit: int) -> float:
        """Probability that measuring `qubit` yields `1`."""
        ...

    def measure(self, qubit: int, seed: int | None = None) -> int:
        """Measure `qubit` in the computational basis, collapsing `ρ`. Returns `0` or `1`."""
        ...

    def reset(self, qubit: int, seed: int | None = None) -> None:
        """Measure `qubit` and reset it to `|0⟩⟨0|`."""
        ...

    def sample(self, shots: int, seed: int | None = None) -> NDArray[np.uintp]:
        """Draw `shots` basis-state indices from the diagonal probabilities."""
        ...

    def sample_counts(self, shots: int, seed: int | None = None) -> dict[str, int]:
        """Sample `shots` bitstrings (qubit 0 rightmost) from the diagonal probabilities."""
        ...

class Charge:
    """A conserved additive Abelian charge (`U(1)` or `Z_n`) for symmetric MPS.

    Used with `MPS.with_charges` and `PeriodicMPS.with_charges`.
    A basis state's charge is the sum (modulo `n` for `Z_n`) of its qubits' values.

    Examples:
        - Particle number on `n` qubits: `Charge.weights([1] * n)`
        - Parity: `Charge.modulo(2, [(0, 1)] * n)`
        - `2 S^z`: `Charge.u1([(1, -1)] * n)`
    """

    @staticmethod
    def u1(values: Sequence[tuple[int, int]]) -> Charge:
        """Create a `U(1)` charge where `values[q] = (val_for_0, val_for_1)`."""
        ...

    @staticmethod
    def modulo(n: int, values: Sequence[tuple[int, int]]) -> Charge:
        """Create a `Z_n` charge (`n >= 1`) added modulo `n`."""
        ...

    @staticmethod
    def weights(weights: Sequence[int]) -> Charge:
        """Create a `U(1)` charge counting `weights[q]` when qubit `q` is `|1⟩` (0 for `|0⟩`)."""
        ...

    @property
    def modulus(self) -> int | None:
        """Modulus `n` for a `Z_n` charge, or `None` for `U(1)`."""
        ...

    @property
    def values(self) -> list[tuple[int, int]]:
        """`(value of |0⟩, value of |1⟩)` for each qubit."""
        ...

    def __repr__(self) -> str: ...

class MPS:
    """Unified open-boundary Matrix Product State for qubit (`d = 2`) and mixed-dimension qudit chains.

    Dispatches automatically between the qubit `Mps` fast path (with TEBD, conserved
    `U(1)`/`Z_n` charges, and Vulkan FP64 GPU sweeps) and the mixed-dimension sparse-MPO
    engine (automatic real `f64` fast-path, auto 2-site vs GSE-1-site DMRG/TDVP, zip-up
    `apply_operator`, and parallel Ferris-Vidal sampling).
    """

    @overload
    def __init__(
        self,
        n_qubits: int,
        max_bond: int = 64,
        cutoff: float = 1e-14,
        seed: int | None = None,
        *,
        gpu: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self,
        n_qubits: Sequence[int],
        max_bond: int = 64,
        cutoff: float = 1e-14,
        seed: int | None = None,
        *,
        gpu: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self,
        *,
        dims: Sequence[int],
        max_bond: int = 64,
        cutoff: float = 1e-14,
        seed: int | None = None,
        gpu: bool = False,
    ) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: Circuit,
        max_bond: int = 64,
        cutoff: float = 1e-14,
        seed: int | None = None,
        *,
        gpu: bool = False,
        noise: NoiseModel | None = None,
    ) -> MPS:
        """Run `circuit` on `|0…0⟩`, optionally following a noisy trajectory under `noise`."""
        ...

    @staticmethod
    def product_state(
        dims: Sequence[int],
        indices: Sequence[int],
        max_bond: int = 64,
        cutoff: float = 1e-12,
        seed: int | None = None,
        *,
        gpu: bool = False,
    ) -> MPS:
        """Computational-basis product state `|indices[0], …, indices[n-1]⟩` for arbitrary `dims`."""
        ...

    @staticmethod
    def from_tensors(
        tensors: Sequence[NDArray[Any]], seed: int | None = None
    ) -> MPS:
        """Construct from per-site 3D NumPy arrays `(chi_L, d_i, chi_R)`."""
        ...

    @staticmethod
    def random(
        n_qubits: int | Sequence[int],
        bond: int = 8,
        seed: int = 0,
        max_bond: int = 64,
        cutoff: float = 1e-14,
        real: bool = True,
        *,
        gpu: bool = False,
    ) -> MPS:
        """Create a random normalised MPS with bond dimension up to `bond`."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of sites (qubits or qudits)."""
        ...

    @property
    def n_sites(self) -> int:
        """Number of sites (alias of `n_qubits`)."""
        ...

    @property
    def dims(self) -> list[int]:
        """Per-site local Hilbert-space dimensions `[d_0, d_1, ...]`."""
        ...

    @property
    def is_real(self) -> bool:
        """Whether the MPS tensors are stored in real `float64` form."""
        ...

    @property
    def bond_dimensions(self) -> list[int]:
        """Bond dimension between each pair of adjacent sites (length `n_sites - 1`)."""
        ...

    @property
    def truncation_error(self) -> float:
        """Cumulative discarded weight from SVD truncations."""
        ...

    @property
    def gpu(self) -> bool:
        """Whether qubit `tdvp` and `dmrg` run effective Hamiltonians on a Vulkan FP64 GPU."""
        ...

    @gpu.setter
    def gpu(self, enabled: bool) -> None: ...
    @property
    def max_bond(self) -> int:
        """Maximum allowed bond dimension `χ`."""
        ...

    @max_bond.setter
    def max_bond(self, max_bond: int) -> None: ...
    @property
    def cutoff(self) -> float:
        """Singular-value discarded-weight truncation cutoff."""
        ...

    @cutoff.setter
    def cutoff(self, cutoff: float) -> None: ...
    @property
    def charges(self) -> list[Charge] | None:
        """Conserved charges of a symmetric MPS (see `with_charges`), or `None`."""
        ...

    @property
    def total_charge(self) -> list[int] | None:
        """Total charge vector of a symmetric MPS, or `None`."""
        ...

    def __repr__(self) -> str: ...
    def __copy__(self) -> MPS: ...
    def __deepcopy__(self, memo: Any) -> MPS: ...
    def copy(self, seed: int | None = None) -> MPS:
        """Return an independent copy of the MPS, optionally with a new RNG `seed`."""
        ...

    def norm(self) -> float: ...
    def norm_sqr(self) -> float:
        """Squared norm `⟨ψ|ψ⟩`."""
        ...

    def dmrg(
        self,
        hamiltonian: Observable,
        max_bond: int = 64,
        cutoff: float = 1e-12,
        max_sweeps: int = 20,
        tolerance: float = 1e-10,
        noise: float = 1e-4,
        noise_decay: float = 0.1,
        gse_mpo: MPO | Operator | None = None,
        gse_sweeps: int | None = None,
        one_site: bool | None = None,
        krylov_dim: int = 12,
    ) -> tuple[float, list[float], bool]:
        """Find the ground state of `hamiltonian` in place by DMRG.

        Returns `(energy, sweep_energies, converged)`. Accepts `PauliSum`, `Operator`,
        `MPO`, Pauli label, or term list.
        """
        ...

    def tebd(
        self,
        hamiltonian: Observable,
        time: float,
        steps: int = 1,
        order: int = 2,
    ) -> None:
        """Evolve a qubit MPS in place by `exp(-iHt)` using `steps` Trotter–Suzuki TEBD steps."""
        ...

    def tdvp(
        self,
        hamiltonian: Observable,
        time: float,
        steps: int = 1,
        max_bond: int | None = None,
        cutoff: float | None = None,
        gse_steps: int | None = None,
        gse_eps: float = 1e-5,
        krylov_dim: int = 14,
        one_site: bool | None = None,
    ) -> None:
        """Evolve in place by `exp(-iHt)` using `steps` TDVP steps."""
        ...

    def tdvp_step(
        self,
        hamiltonian: Observable,
        dt: float,
        max_bond: int | None = None,
        cutoff: float | None = None,
        krylov_dim: int = 14,
        one_site: bool | None = None,
        auto_gse: bool | None = None,
    ) -> None:
        """Single TDVP step `exp(-i H dt)` (for time-dependent ramps `H(t)`)."""
        ...

    def run(self, circuit: Circuit, noise: NoiseModel | None = None) -> list[int] | None:
        """Apply `circuit` in place, optionally with a `NoiseModel` (qubit MPS).

        Returns classical outcomes if non-unitary, else `None`.
        """
        ...

    def sample_circuit(
        self,
        circuit: Circuit,
        shots: int,
        noise: NoiseModel | None = None,
        seed: int | None = None,
    ) -> dict[Any, int]:
        """Run `circuit` `shots` times from this MPS (unchanged), optionally with `noise`, and return outcome counts."""
        ...

    @overload
    def expectation(self, observable: Observable) -> float: ...
    @overload
    def expectation(self, observable: Sequence[Observable]) -> NDArray[np.float64]: ...

    @overload
    def expectation_complex(self, observable: Observable) -> complex: ...
    @overload
    def expectation_complex(self, observable: Sequence[Observable]) -> NDArray[np.complex128]: ...

    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[float],
        observable: Observable,
    ) -> tuple[float, NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[float],
        observable: Sequence[Observable],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[Sequence[float]],
        observable: Observable | Sequence[Observable],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: NDArray[Any],
        observable: Observable | Sequence[Observable],
    ) -> tuple[float | NDArray[np.float64], NDArray[np.float64]]: ...

    def local_probabilities(self) -> list[NDArray[np.float64]]:
        """Exact single-site diagonal probabilities `p_i(s)` at every site."""
        ...

    def apply_operator(
        self,
        operator: Observable,
        max_bond: int | None = None,
        cutoff: float = 0.0,
    ) -> MPS:
        """Apply any linear operator (`PauliSum`, `Operator`, `MPO`, etc.) via zip-up contraction."""
        ...

    def enrich_krylov(
        self,
        mpo: MPO | Operator,
        eps: float = 1e-5,
        max_bond: int | None = None,
    ) -> None:
        """Krylov global subspace expansion (zero state perturbation)."""
        ...

    def to_tensors(self) -> list[NDArray[np.float64] | NDArray[np.complex128]]:
        """Export site tensors as 3D NumPy arrays `(chi_L, d_i, chi_R)`."""
        ...

    def compress(self, max_bond: int, cutoff: float = 0.0) -> None:
        """Compress the MPS in place to bond dimension `<= max_bond` and `cutoff`."""
        ...

    def canonicalize_right(self) -> None:
        """Bring the MPS into right-canonical form (orthogonality center at site 0)."""
        ...

    def inner(self, other: MPS) -> complex:
        """Inner product `⟨self|other⟩`."""
        ...

    def add_superposition(
        self,
        other: MPS,
        c1: float | complex = 1.0,
        c2: float | complex = 1.0,
        normalize: bool = True,
    ) -> MPS:
        """Form the direct-sum superposition `c1 * self + c2 * other` (optionally normalised)."""
        ...

    def amplitude(self, state: BasisState) -> complex:
        """Exact amplitude of a basis state (bitstring or little-endian integer index)."""
        ...

    def to_statevector(self) -> Statevector:
        """Expand to a full `Statevector`."""
        ...

    @overload
    def project(self, qubits: int, outcome: int) -> float: ...
    @overload
    def project(
        self, qubits: Sequence[tuple[int, int]], outcome: None = None
    ) -> float: ...
    def project(
        self, qubits: int | Sequence[tuple[int, int]], outcome: int | None = None
    ) -> float:
        """Post-select onto `|outcome⟩⟨outcome|` on one or more qubits and renormalise."""
        ...

    def with_charges(self, charges: Sequence[Charge]) -> MPS:
        """Convert a qubit MPS to a block-sparse symmetric MPS conserving `charges`."""
        ...

    def to_dense(self) -> MPS:
        """Convert a symmetric MPS back to a dense MPS."""
        ...

    def bond_sectors(self, bond: int) -> BondSectors | None:
        """Return `[(left_charges, dim), ...]` for `bond`, or `None`."""
        ...

    def sample(self, shots: int, seed: int | None = None) -> NDArray[Any]:
        """Draw `shots` samples (1-D indices for qubit MPS, 2-D `(shots, n_sites)` for qudits)."""
        ...

    def probability_one(self, qubit: int) -> float:
        """Probability that measuring `qubit`/site yields `1`."""
        ...

    def measure(self, qubit: int, seed: int | None = None) -> int:
        """Measure `qubit`/site in the computational basis, collapsing the MPS. Returns `0..d-1`."""
        ...

    def reset(self, qubit: int, seed: int | None = None) -> None:
        """Measure `qubit`/site and reset it to `|0⟩`."""
        ...

    def sample_counts(self, shots: int, seed: int | None = None) -> dict[Any, int]:
        """Sample `shots` outcomes without modifying the state (arbitrary chain length)."""
        ...

class PeriodicMPS:
    """Periodic-trace Matrix Product State on a closed ring of qubits.

    Represents `ψ(b_0 … b_{n-1}) = Tr(A[0][b_0] ⋯ A[n-1][b_{n-1}])`, preserving
    translation symmetry across the `(n - 1, 0)` seam with Pippan–White–Evertz
    adaptive transfer-matrix compression for periodic DMRG, TDVP, and TEBD.
    """

    def __init__(
        self,
        n_qubits: int,
        max_bond: int = 64,
        cutoff: float = 1e-14,
        transfer_rank: int | None = None,
        transfer_cutoff: float = 1e-12,
        seed: int | None = None,
        *,
        gpu: bool = False,
    ) -> None:
        """Initialise `|0…0⟩` on a closed ring of `n_qubits` qubits."""
        ...

    @staticmethod
    def from_circuit(
        circuit: Circuit,
        max_bond: int = 64,
        cutoff: float = 1e-14,
        seed: int | None = None,
        *,
        gpu: bool = False,
        encoding: Encoding | None = None,
    ) -> PeriodicMPS:
        """Run `circuit` on `|0…0⟩` on the periodic ring."""
        ...

    @staticmethod
    def from_mps(mps: MPS) -> PeriodicMPS:
        """Wrap an open-boundary `MPS` as a `PeriodicMPS` with seam bond 1."""
        ...

    @staticmethod
    def random(
        n_qubits: int,
        bond: int = 4,
        seed: int = 0,
        max_bond: int = 64,
        cutoff: float = 1e-14,
        *,
        gpu: bool = False,
    ) -> PeriodicMPS:
        """Create a random normalised periodic MPS with bond dimension `bond` on every ring bond."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of qubits on the ring."""
        ...

    @property
    def bond_dimensions(self) -> list[int]:
        """Bond dimensions of every ring bond (length `n_qubits`; last entry is the `(n - 1, 0)` seam)."""
        ...

    @property
    def truncation_error(self) -> float:
        """Cumulative discarded weight from truncations."""
        ...

    @property
    def gpu(self) -> bool:
        """Whether periodic DMRG and TDVP local operators run on a Vulkan FP64 GPU."""
        ...

    @gpu.setter
    def gpu(self, enabled: bool) -> None: ...
    @property
    def max_bond(self) -> int:
        """Maximum allowed bond dimension `χ`."""
        ...

    @max_bond.setter
    def max_bond(self, max_bond: int) -> None: ...
    @property
    def cutoff(self) -> float:
        """Singular-value truncation cutoff."""
        ...

    @cutoff.setter
    def cutoff(self, cutoff: float) -> None: ...
    @property
    def transfer_rank(self) -> int | None:
        """PWE opposite-half transfer-matrix rank cap (`None` = adaptive, `0` = exact)."""
        ...

    @transfer_rank.setter
    def transfer_rank(self, rank: int | None) -> None: ...
    @property
    def transfer_cutoff(self) -> float:
        """Relative singular-value cutoff for PWE transfer-matrix compression."""
        ...

    @transfer_cutoff.setter
    def transfer_cutoff(self, cutoff: float) -> None: ...
    @property
    def charges(self) -> list[Charge] | None:
        """Conserved charges of a symmetric periodic MPS, or `None`."""
        ...

    @property
    def total_charge(self) -> list[int] | None:
        """Total charge vector of a symmetric periodic MPS, or `None`."""
        ...

    def __repr__(self) -> str: ...
    def __copy__(self) -> PeriodicMPS: ...
    def __deepcopy__(self, memo: Any) -> PeriodicMPS: ...
    def copy(self, seed: int | None = None) -> PeriodicMPS:
        """Return an independent copy, optionally with a new RNG `seed`."""
        ...

    def norm_sqr(self) -> float:
        """Exact periodic trace squared norm `⟨ψ|ψ⟩`."""
        ...

    def normalize(self) -> None:
        """Normalize the periodic MPS in place."""
        ...

    def inner(self, other: PeriodicMPS) -> complex:
        """Exact periodic trace inner product `⟨self|other⟩`."""
        ...

    def dmrg(
        self,
        hamiltonian: Observable,
        max_bond: int = 64,
        cutoff: float = 1e-12,
        max_sweeps: int = 20,
        tolerance: float = 1e-10,
        noise: float = 1e-4,
        noise_decay: float = 0.1,
    ) -> tuple[float, list[float], bool]:
        """Find the ground state on the periodic ring by periodic DMRG.

        Returns `(energy, sweep_energies, converged)`.
        """
        ...

    def tdvp(
        self, hamiltonian: Observable, time: float, steps: int = 1
    ) -> None:
        """Evolve in place by `exp(-iHt)` with `steps` second-order periodic TDVP steps."""
        ...

    def tebd(
        self,
        hamiltonian: Observable,
        time: float,
        steps: int = 1,
        order: int = 2,
    ) -> None:
        """Evolve in place by `exp(-iHt)` with `steps` periodic TEBD steps."""
        ...

    def run(self, circuit: Circuit) -> None:
        """Apply a unitary `circuit` in place on the periodic ring."""
        ...

    @overload
    def expectation(self, observable: Observable) -> float: ...
    @overload
    def expectation(self, observable: Sequence[Observable]) -> NDArray[np.float64]: ...

    def amplitude(self, state: BasisState) -> complex:
        """Exact periodic trace amplitude of a basis state."""
        ...

    def to_statevector(self) -> Statevector:
        """Expand to a full `Statevector` (up to 24 qubits)."""
        ...

    def with_charges(self, charges: Sequence[Charge]) -> PeriodicMPS:
        """Convert to a symmetric `PeriodicMPS` conserving `charges`."""
        ...

    def to_dense(self) -> PeriodicMPS:
        """Convert a symmetric periodic MPS back to a dense `PeriodicMPS`."""
        ...

    def bond_sectors(self, bond: int) -> BondSectors | None:
        """Sectors of ring bond `bond` (`n_qubits - 1` is the `(n - 1, 0)` seam bond)."""
        ...

    @overload
    def project(self, qubits: int, outcome: int) -> float: ...
    @overload
    def project(
        self, qubits: Sequence[tuple[int, int]], outcome: None = None
    ) -> float: ...
    def project(
        self, qubits: int | Sequence[tuple[int, int]], outcome: int | None = None
    ) -> float:
        """Post-select onto `|outcome⟩⟨outcome|` on one or more qubits and renormalise."""
        ...

    def sample(self, shots: int, seed: int | None = None) -> NDArray[np.uintp]:
        """Draw `shots` basis-state indices (up to 64 qubits)."""
        ...

    def probability_one(self, qubit: int) -> float:
        """Probability that measuring `qubit` yields `1`."""
        ...

    def measure(self, qubit: int, seed: int | None = None) -> int:
        """Measure `qubit` in the computational basis, collapsing the ring MPS. Returns `0` or `1`."""
        ...

    def reset(self, qubit: int, seed: int | None = None) -> None:
        """Measure `qubit` and reset it to `|0⟩`."""
        ...

    def sample_counts(self, shots: int, seed: int | None = None) -> dict[str, int]:
        """Sample `shots` bitstrings (qubit 0 rightmost; arbitrary ring length)."""
        ...

class GpuStatevector:
    """A statevector in GPU memory, simulated via Vulkan 1.2 compute shaders.

    Works on any NVIDIA, AMD, Intel, or Apple Silicon GPU with a Vulkan 1.2 driver
    (no CUDA or ROCm). Supports the same four dtypes as CPU `Statevector`
    (`complex128`, `complex64`, `float64`/`real`, `float32`) and splits states across
    as many GPU buffers as needed (bounded only by VRAM).
    Available in builds compiled with the `gpu` feature (included in Linux, Windows, and macOS wheels).
    """

    def __init__(
        self,
        n_qubits: int,
        seed: int | None = None,
        dtype: GpuDType | None = None,
    ) -> None:
        """Initialise `|0…0⟩` on the GPU.

        Args:
            n_qubits: Number of qubits (bounded only by GPU memory).
            seed: Optional RNG seed.
            dtype: `"complex128"` (`"complex"`), `"complex64"`, `"float64"` (`"real"`),
                `"float32"`, or `None` (automatically chooses the GPU's highest supported
                complex precision).
        """
        ...

    @staticmethod
    def from_circuit(
        circuit: Circuit,
        seed: int | None = None,
        dtype: GpuDType | None = None,
        noise: NoiseModel | None = None,
        encoding: Encoding | None = None,
    ) -> GpuStatevector:
        """Run `circuit` from `|0…0⟩` on the GPU, optionally following a noisy trajectory."""
        ...

    @staticmethod
    def from_amplitudes(
        amplitudes: NDArray[np.complex128]
        | NDArray[np.complex64]
        | NDArray[np.float64]
        | NDArray[np.float32],
        seed: int | None = None,
        dtype: GpuDType | None = None,
    ) -> GpuStatevector:
        """Upload a 1-D NumPy array whose length is a power of two."""
        ...

    @property
    def dtype(self) -> ResolvedGpuDType:
        """Active GPU precision: `"complex128"`, `"complex64"`, `"float64"`, or `"float32"`."""
        ...

    @property
    def n_qubits(self) -> int:
        """Number of qubits."""
        ...

    @property
    def device(self) -> str:
        """Name of the Vulkan GPU hosting this statevector."""
        ...

    def __repr__(self) -> str: ...
    def run(self, circuit: Circuit, noise: NoiseModel | None = None) -> list[int] | None:
        """Apply `circuit` on the GPU, optionally with a `NoiseModel`. Returns classical bits if non-unitary, else `None`."""
        ...

    def sample_circuit(
        self,
        circuit: Circuit,
        shots: int,
        noise: NoiseModel | None = None,
        seed: int | None = None,
    ) -> dict[str, int]:
        """Run `circuit` `shots` times from this GPU state (unchanged), optionally with `noise`, and return bitstring counts."""
        ...

    def amplitudes(
        self,
    ) -> NDArray[np.complex128] | NDArray[np.complex64] | NDArray[np.float64] | NDArray[np.float32]:
        """Download all amplitudes from the GPU in the state's native dtype."""
        ...

    def to_statevector(self, seed: int | None = None) -> Statevector:
        """Download into a CPU `Statevector`, preserving the active dtype."""
        ...

    @overload
    def expectation(self, observable: Observable) -> float: ...
    @overload
    def expectation(self, observable: Sequence[Observable]) -> NDArray[np.float64]: ...

    def evolve(self, hamiltonian: Observable, time: float) -> None:
        """Evolve in place by exact `exp(-iHt)` on the GPU via Krylov time-stepping."""
        ...

    def apply_operator(self, operator: Observable) -> GpuStatevector:
        """Apply a linear operator on the GPU, returning `H|ψ⟩` as a new `GpuStatevector`."""
        ...

    def copy(self, seed: int | None = None) -> GpuStatevector:
        """Return a copy of this state on the same GPU."""
        ...

    def __copy__(self) -> GpuStatevector: ...

    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[float],
        observable: Observable,
    ) -> tuple[float, NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[float],
        observable: Sequence[Observable],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: Sequence[Sequence[float]],
        observable: Observable | Sequence[Observable],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    @overload
    def expectation_gradient(
        self,
        circuit: Circuit,
        parameters: NDArray[Any],
        observable: Observable | Sequence[Observable],
    ) -> tuple[float | NDArray[np.float64], NDArray[np.float64]]: ...

    @staticmethod
    def adjoint_gradient(
        circuit: Circuit,
        parameters: Sequence[float],
        final_state: GpuStatevector,
        cotangent: GpuStatevector,
    ) -> NDArray[np.float64]:
        """Compute the adjoint gradient of a real loss on the GPU (see `Statevector.adjoint_gradient`)."""
        ...

    def norm_sqr(self) -> float:
        """Compute `⟨ψ|ψ⟩` on the GPU."""
        ...

    def probability_one(self, qubit: int) -> float:
        """Probability that measuring `qubit` yields `1`, computed on the GPU."""
        ...

    def measure(self, qubit: int, seed: int | None = None) -> int:
        """Measure `qubit`, collapsing the state on the GPU. Returns `0` or `1`."""
        ...

    def reset(self, qubit: int, seed: int | None = None) -> None:
        """Measure `qubit` and reset it to `|0⟩` on the GPU."""
        ...

    def sample(self, shots: int, seed: int | None = None) -> NDArray[np.uintp]:
        """Draw `shots` basis-state indices on the GPU without downloading the full state."""
        ...

    def sample_counts(self, shots: int, seed: int | None = None) -> dict[str, int]:
        """Sample `shots` bitstrings (qubit 0 rightmost) on the GPU."""
        ...

def gpu_device() -> str | None:
    """Return the name of the Vulkan GPU ketrs would use, or `None` if unavailable."""
    ...

def lowest_eigenstates(
    hamiltonian: Observable,
    n_qubits: int | None = None,
    k: int = 1,
    dtype: DType = "complex",
    tolerance: float = 1e-9,
    max_iterations: int = 1000,
    seed: int = 0,
    sector: SectorBasis | None = None,
) -> list[Eigenstate]:
    """Compute the `k` lowest eigenstates of `hamiltonian` by matrix-free Lanczos with deflation.

    Accepts `PauliSum`, `SparseOperator`, `Operator`, `MPO`, or Pauli labels/lists.
    `n_qubits` is inferred automatically from `hamiltonian` (or `sector`) when omitted.
    Pass `sector` to solve inside a conserved `SectorBasis` subspace.
    """
    ...

def from_qasm(source: str) -> Circuit:
    """Parse an OpenQASM 3 (or 2) program into a `Circuit`.

    Supports registers, `input` parameters, standard gates and `qelib1.inc`,
    `gate` definitions, `def` subroutines, `inv`/`ctrl`/`negctrl`/`pow`
    modifiers, measurement, reset, classical assignments, `if`, `while`, and `for`.
    """
    ...

def qft(n_qubits: int) -> Circuit:
    """Build an `n_qubits`-qubit Quantum Fourier Transform circuit (matching Qiskit's `QFT`)."""
    ...

def ghz(n_qubits: int) -> Circuit:
    """Build a circuit preparing the `n_qubits`-qubit GHZ state `(|0…0⟩ + |1…1⟩) / √2`."""
    ...

CvArg = float | Parameter | Measured
ComplexMatrix = NDArray[np.complex128] | NDArray[np.float64] | Sequence[Sequence[complex]]
RealMatrix = NDArray[np.float64] | Sequence[Sequence[float]]
ComplexVector = NDArray[np.complex128] | NDArray[np.float64] | Sequence[complex]

class Measured:
    """A measurement result slot, or a linear form `scale * m + offset` of one,
    for feed-forward arguments in `ModeCircuit`."""

    @property
    def index(self) -> int: ...
    @property
    def scale(self) -> float: ...
    @property
    def offset(self) -> float: ...
    def __mul__(self, k: float) -> Measured: ...
    def __rmul__(self, k: float) -> Measured: ...
    def __truediv__(self, k: float) -> Measured: ...
    def __add__(self, k: float) -> Measured: ...
    def __radd__(self, k: float) -> Measured: ...
    def __sub__(self, k: float) -> Measured: ...
    def __rsub__(self, k: float) -> Measured: ...
    def __neg__(self) -> Measured: ...
    def __repr__(self) -> str: ...

class ModeState:
    """A single-mode input state for `ModeCircuit.set_input`."""

    @staticmethod
    def vacuum() -> ModeState: ...
    @staticmethod
    def fock(n: int) -> ModeState: ...
    @staticmethod
    def coherent(r: float, phi: float = 0.0) -> ModeState: ...
    @staticmethod
    def squeezed(r: float, phi: float = 0.0) -> ModeState: ...
    @staticmethod
    def thermal(mean_photons: float) -> ModeState: ...
    @staticmethod
    def cat(r: float, phi: float = 0.0, parity: float = 0.0) -> ModeState: ...
    @staticmethod
    def gkp(epsilon: float, theta: float = 0.0, phi: float = 0.0) -> ModeState: ...
    @staticmethod
    def fock_vector(amplitudes: ComplexVector) -> ModeState: ...
    @property
    def is_gaussian(self) -> bool: ...
    @property
    def is_pure(self) -> bool: ...
    @property
    def is_fock(self) -> bool: ...
    def __repr__(self) -> str: ...

class ModeCircuit:
    """A continuous-variable (qumode) circuit with Strawberry Fields conventions (`hbar = 2`)."""

    def __init__(self, n_modes: int) -> None: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def n_parameters(self) -> int: ...
    @property
    def n_results(self) -> int: ...
    @property
    def is_gaussian(self) -> bool: ...
    @property
    def is_passive(self) -> bool: ...
    @property
    def conserves_photons(self) -> bool: ...
    @property
    def is_unitary(self) -> bool: ...
    def parameter(self) -> Parameter: ...
    def parameters(self, n: int) -> list[Parameter]: ...
    def bind(self, values: Sequence[float]) -> ModeCircuit: ...
    def set_input(self, mode: int, state: ModeState) -> ModeCircuit: ...
    def rotation(self, phi: CvArg, mode: int) -> ModeCircuit: ...
    def displace(self, r: CvArg, phi: CvArg, mode: int) -> ModeCircuit: ...
    def squeeze(self, r: CvArg, phi: CvArg, mode: int) -> ModeCircuit: ...
    def quadratic_phase(self, s: CvArg, mode: int) -> ModeCircuit: ...
    def cubic_phase(self, gamma: CvArg, mode: int) -> ModeCircuit: ...
    def kerr(self, kappa: CvArg, mode: int) -> ModeCircuit: ...
    def beam_splitter(self, theta: CvArg, phi: CvArg, a: int, b: int) -> ModeCircuit: ...
    def two_mode_squeeze(self, r: CvArg, phi: CvArg, a: int, b: int) -> ModeCircuit: ...
    def cx(self, s: CvArg, a: int, b: int) -> ModeCircuit: ...
    def cz(self, s: CvArg, a: int, b: int) -> ModeCircuit: ...
    def cross_kerr(self, kappa: CvArg, a: int, b: int) -> ModeCircuit: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> ModeCircuit: ...
    def apply_channel(self, channel: CvChannel, mode: int) -> ModeCircuit: ...
    def measure_homodyne(self, phi: CvArg, mode: int) -> Measured: ...
    def measure_x(self, mode: int) -> Measured: ...
    def measure_p(self, mode: int) -> Measured: ...
    def measure_heterodyne(self, mode: int) -> tuple[Measured, Measured]: ...
    def measure_photons(self, mode: int) -> Measured: ...
    def measure_threshold(self, mode: int) -> Measured: ...
    def __repr__(self) -> str: ...

class GaussianState:
    """Exact Gaussian state simulator in `xxpp` quadrature covariance representation (`hbar = 2`)."""

    def __init__(self, n_modes: int, seed: int | None = None) -> None: ...
    @staticmethod
    def from_moments(
        means: Sequence[float], cov: RealMatrix, seed: int | None = None
    ) -> GaussianState: ...
    @staticmethod
    def from_circuit(circuit: ModeCircuit, seed: int | None = None) -> GaussianState: ...
    def run(self, circuit: ModeCircuit) -> NDArray[np.float64] | None: ...
    @staticmethod
    def run_trajectory(
        circuit: ModeCircuit, seed: int | None = None
    ) -> tuple[GaussianState, NDArray[np.float64]]: ...
    @staticmethod
    def sample_circuit(
        circuit: ModeCircuit, shots: int, seed: int | None = None
    ) -> NDArray[np.float64]: ...
    @property
    def n_modes(self) -> int: ...
    def means(self) -> NDArray[np.float64]: ...
    def cov(self) -> NDArray[np.float64]: ...
    def mean_x(self, mode: int) -> float: ...
    def mean_p(self, mode: int) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def purity(self) -> float: ...
    def reduced(self, modes: Sequence[int]) -> GaussianState: ...
    def wigner(self, x: Sequence[float], p: Sequence[float]) -> float: ...
    def vacuum_probability(self) -> float: ...
    def fock_probability(self, pattern: Sequence[int]) -> float: ...
    def threshold_probability(self, clicks: Sequence[bool]) -> float: ...
    def rotation(self, phi: float, mode: int) -> GaussianState: ...
    def displace(self, r: float, phi: float, mode: int) -> GaussianState: ...
    def squeeze(self, r: float, phi: float, mode: int) -> GaussianState: ...
    def quadratic_phase(self, s: float, mode: int) -> GaussianState: ...
    def beam_splitter(self, theta: float, phi: float, a: int, b: int) -> GaussianState: ...
    def two_mode_squeeze(self, r: float, phi: float, a: int, b: int) -> GaussianState: ...
    def cx(self, s: float, a: int, b: int) -> GaussianState: ...
    def cz(self, s: float, a: int, b: int) -> GaussianState: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> GaussianState: ...
    def symplectic(self, modes: Sequence[int], matrix: RealMatrix) -> GaussianState: ...
    def loss(self, mode: int, eta: float) -> GaussianState: ...
    def thermal_loss(self, mode: int, eta: float, mean_photons: float) -> GaussianState: ...
    def additive_noise(self, mode: int, variance: float) -> GaussianState: ...
    def apply_channel(self, channel: CvChannel, mode: int) -> GaussianState: ...
    def measure_homodyne(self, phi: float, mode: int) -> float: ...
    def postselect_homodyne(self, phi: float, outcome: float, mode: int) -> float: ...
    def measure_heterodyne(self, mode: int) -> tuple[float, float]: ...
    def postselect_heterodyne(self, re: float, im: float, mode: int) -> float: ...
    def sample_pnr(
        self, shots: int, max_photons: int | None = None
    ) -> NDArray[np.uintp]: ...
    def sample_threshold(self, shots: int) -> NDArray[np.bool_]: ...
    def __repr__(self) -> str: ...

class CvChannel:
    """A single-mode continuous-variable noise channel (`hbar = 2`)."""

    @staticmethod
    def loss(eta: float) -> CvChannel: ...
    @staticmethod
    def thermal_loss(eta: float, mean_photons: float) -> CvChannel: ...
    @staticmethod
    def dephasing(sigma: float) -> CvChannel: ...
    @staticmethod
    def additive_noise(variance: float) -> CvChannel: ...
    def __repr__(self) -> str: ...

class FixedNFockState:
    """Exact photon-number-conserving Fock simulator in the `C(m + N - 1, N)` subspace."""

    @staticmethod
    def basis_dim(n_modes: int, n_photons: int) -> int: ...
    @staticmethod
    def from_fock(pattern: Sequence[int], seed: int | None = None) -> FixedNFockState: ...
    @staticmethod
    def from_passive_unitary(
        input: Sequence[int], unitary: ComplexMatrix, seed: int | None = None
    ) -> FixedNFockState: ...
    @staticmethod
    def from_circuit(circuit: ModeCircuit, seed: int | None = None) -> FixedNFockState: ...
    def run(self, circuit: ModeCircuit) -> NDArray[np.float64] | None: ...
    @staticmethod
    def run_trajectory(
        circuit: ModeCircuit, seed: int | None = None
    ) -> tuple[FixedNFockState, NDArray[np.float64]]: ...
    @staticmethod
    def sample_circuit(
        circuit: ModeCircuit, shots: int, seed: int | None = None
    ) -> NDArray[np.float64]: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def n_photons(self) -> int: ...
    @property
    def dim(self) -> int: ...
    def amplitudes(self) -> NDArray[np.complex128]: ...
    def basis(self) -> list[list[int]]: ...
    def probabilities(self) -> NDArray[np.float64]: ...
    def amplitude(self, pattern: Sequence[int]) -> complex: ...
    def probability(self, pattern: Sequence[int]) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def rotation(self, phi: float, mode: int) -> FixedNFockState: ...
    def kerr(self, kappa: float, mode: int) -> FixedNFockState: ...
    def cross_kerr(self, kappa: float, a: int, b: int) -> FixedNFockState: ...
    def beam_splitter(self, theta: float, phi: float, a: int, b: int) -> FixedNFockState: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> FixedNFockState: ...
    def measure_photons(self, mode: int) -> int: ...
    def measure_threshold(self, mode: int) -> bool: ...
    def __repr__(self) -> str: ...

class FockState:
    """Universal cutoff Fock statevector (`cutoff^n_modes` amplitudes)."""

    def __init__(self, n_modes: int, cutoff: int, seed: int | None = None) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: ModeCircuit, cutoff: int | None = None, seed: int | None = None
    ) -> FockState: ...
    def run(self, circuit: ModeCircuit) -> NDArray[np.float64] | None: ...
    @staticmethod
    def run_trajectory(
        circuit: ModeCircuit, cutoff: int | None = None, seed: int | None = None
    ) -> tuple[FockState, NDArray[np.float64]]: ...
    @staticmethod
    def sample_circuit(
        circuit: ModeCircuit,
        shots: int,
        cutoff: int | None = None,
        seed: int | None = None,
    ) -> NDArray[np.float64]: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def cutoff(self) -> int: ...
    def amplitudes(self) -> NDArray[np.complex128]: ...
    def probabilities(self) -> NDArray[np.float64]: ...
    def amplitude(self, pattern: Sequence[int]) -> complex: ...
    def probability(self, pattern: Sequence[int]) -> float: ...
    def norm_sqr(self) -> float: ...
    def truncation_error(self) -> float: ...
    def boundary_weight(self) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def mean_x(self, mode: int) -> float: ...
    def mean_p(self, mode: int) -> float: ...
    def rotation(self, phi: float, mode: int) -> FockState: ...
    def displace(self, r: float, phi: float, mode: int) -> FockState: ...
    def squeeze(self, r: float, phi: float, mode: int) -> FockState: ...
    def quadratic_phase(self, s: float, mode: int) -> FockState: ...
    def cubic_phase(self, gamma: float, mode: int) -> FockState: ...
    def kerr(self, kappa: float, mode: int) -> FockState: ...
    def beam_splitter(self, theta: float, phi: float, a: int, b: int) -> FockState: ...
    def two_mode_squeeze(self, r: float, phi: float, a: int, b: int) -> FockState: ...
    def cx(self, s: float, a: int, b: int) -> FockState: ...
    def cz(self, s: float, a: int, b: int) -> FockState: ...
    def cross_kerr(self, kappa: float, a: int, b: int) -> FockState: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> FockState: ...
    def apply_channel(self, channel: CvChannel, mode: int) -> FockState: ...
    def measure_photons(self, mode: int) -> int: ...
    def measure_threshold(self, mode: int) -> bool: ...
    def measure_homodyne(self, phi: float, mode: int) -> float: ...
    def measure_heterodyne(self, mode: int) -> tuple[float, float]: ...
    def __repr__(self) -> str: ...

class FockDensityMatrix:
    """Mixed-state cutoff Fock density matrix (`cutoff^m × cutoff^m`)."""

    def __init__(self, n_modes: int, cutoff: int) -> None: ...
    @staticmethod
    def from_state(state: FockState) -> FockDensityMatrix: ...
    @staticmethod
    def from_circuit(
        circuit: ModeCircuit, cutoff: int | None = None
    ) -> FockDensityMatrix: ...
    def run(self, circuit: ModeCircuit) -> None: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def cutoff(self) -> int: ...
    @property
    def dim(self) -> int: ...
    def to_matrix(self) -> NDArray[np.complex128]: ...
    def trace(self) -> float: ...
    def truncation_error(self) -> float: ...
    def purity(self) -> float: ...
    def probabilities(self) -> NDArray[np.float64]: ...
    def probability(self, pattern: Sequence[int]) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def mean_x(self, mode: int) -> float: ...
    def mean_p(self, mode: int) -> float: ...
    def apply_channel(self, channel: CvChannel, mode: int) -> FockDensityMatrix: ...
    def __repr__(self) -> str: ...

def hafnian(matrix: ComplexMatrix, loop: bool = False) -> complex:
    """Compute the hafnian (or loop hafnian when `loop=True`) of a square symmetric matrix."""
    ...

def loop_hafnian(matrix: ComplexMatrix, diag: ComplexVector | None = None) -> complex:
    """Compute the loop hafnian of a square symmetric matrix with optional explicit loop weights."""
    ...

def hafnian_repeated(
    matrix: ComplexMatrix,
    repeats: Sequence[int],
    loop: bool = False,
    diag: ComplexVector | None = None,
) -> complex:
    """Compute the hafnian (or loop hafnian) of a symmetric matrix with repeated rows/columns."""
    ...

def loop_hafnian_batch(
    matrix: ComplexMatrix,
    fixed_repeats: Sequence[int],
    cutoff: int,
    diag: ComplexVector | None = None,
) -> NDArray[np.complex128]:
    """Compute batched loop hafnians for repeat counts `0..=cutoff` on the last mode.

    `matrix` must be `m × m` (`m >= 1`) and symmetric, with `len(fixed_repeats) == m - 1`
    giving repeat counts for modes `0..m - 1`. Loop weights default to `np.diag(matrix)`
    when `diag` is `None`. Returns a `complex128` array of shape `(cutoff + 1,)` where
    `out[nk] == hafnian_repeated(matrix, [*fixed_repeats, nk], loop=True, diag=diag)`.
    """
    ...

def torontonian(matrix: ComplexMatrix) -> complex:
    """Compute the torontonian of a `2m × 2m` matrix in `xxpp` ordering."""
    ...

class GaussianMixture:
    """Linear-combination-of-Gaussians simulator (Bourassa et al. 2021) for
    Gaussian circuits on cat, GKP, Fock, and Gaussian inputs."""

    def __init__(
        self,
        n_modes: int,
        prune_tol: float = 1e-6,
        merge_tol: float = 1e-9,
        fock_step: float = 1e-3,
        seed: int | None = None,
    ) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: ModeCircuit,
        prune_tol: float = 1e-6,
        merge_tol: float = 1e-9,
        fock_step: float = 1e-3,
        seed: int | None = None,
    ) -> GaussianMixture: ...
    def run(self, circuit: ModeCircuit) -> NDArray[np.float64] | None: ...
    @staticmethod
    def run_trajectory(
        circuit: ModeCircuit,
        prune_tol: float = 1e-6,
        merge_tol: float = 1e-9,
        fock_step: float = 1e-3,
        seed: int | None = None,
    ) -> tuple[GaussianMixture, NDArray[np.float64]]: ...
    @staticmethod
    def sample_circuit(
        circuit: ModeCircuit,
        shots: int,
        prune_tol: float = 1e-6,
        merge_tol: float = 1e-9,
        fock_step: float = 1e-3,
        seed: int | None = None,
    ) -> NDArray[np.float64]: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def n_terms(self) -> int: ...
    @property
    def error_bound(self) -> float: ...
    def wigner(self, x: Sequence[float], p: Sequence[float]) -> float: ...
    def homodyne_pdf(self, phi: float, q: float, mode: int) -> float: ...
    def mean_x(self, mode: int) -> float: ...
    def mean_p(self, mode: int) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def rotation(self, phi: float, mode: int) -> GaussianMixture: ...
    def displace(self, r: float, phi: float, mode: int) -> GaussianMixture: ...
    def squeeze(self, r: float, phi: float, mode: int) -> GaussianMixture: ...
    def quadratic_phase(self, s: float, mode: int) -> GaussianMixture: ...
    def beam_splitter(self, theta: float, phi: float, a: int, b: int) -> GaussianMixture: ...
    def two_mode_squeeze(self, r: float, phi: float, a: int, b: int) -> GaussianMixture: ...
    def cx(self, s: float, a: int, b: int) -> GaussianMixture: ...
    def cz(self, s: float, a: int, b: int) -> GaussianMixture: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> GaussianMixture: ...
    def apply_channel(self, channel: CvChannel, mode: int) -> GaussianMixture: ...
    def measure_homodyne(self, phi: float, mode: int) -> float: ...
    def postselect_homodyne(self, phi: float, outcome: float, mode: int) -> float: ...
    def measure_heterodyne(self, mode: int) -> tuple[float, float]: ...
    def postselect_heterodyne(self, re: float, im: float, mode: int) -> float: ...
    def __repr__(self) -> str: ...

class WindowSampler:
    """Sliding-window sampler for local / streaming CV circuits (e.g. time-bin loops)."""

    @staticmethod
    def max_window_width(circuit: ModeCircuit) -> int: ...
    @staticmethod
    def sample(
        circuit: ModeCircuit,
        shots: int,
        cutoff: int | None = None,
        seed: int | None = None,
    ) -> NDArray[np.float64]: ...

def permanent(matrix: ComplexMatrix) -> complex:
    """Compute the exact permanent of a square matrix via Glynn's Gray-code formula."""
    ...

class BosonSampler:
    """Reusable boson sampler for unitary (`U†U = I`) and lossy sub-unitary (`U†U ≼ I`) matrices."""

    def __init__(self, unitary: ComplexMatrix) -> None: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def is_unitary(self) -> bool: ...
    @property
    def max_transmission(self) -> float: ...
    def sample(
        self,
        input: Sequence[int],
        shots: int,
        seed: int | None = None,
        *,
        input_loss: float = 0.0,
        detector_efficiency: float = 1.0,
        distinguishable: bool = False,
        min_photons: int | None = None,
    ) -> NDArray[np.uintp]:
        """Draw `shots` output occupation vectors of shape `(shots, n_modes)`."""
        ...

    def __repr__(self) -> str: ...

def boson_sample(
    unitary: ComplexMatrix,
    input: Sequence[int],
    shots: int,
    seed: int | None = None,
    *,
    input_loss: float = 0.0,
    detector_efficiency: float = 1.0,
    distinguishable: bool = False,
    min_photons: int | None = None,
) -> NDArray[np.uintp]:
    """Draw exact boson samples via Clifford & Clifford (2018 / 2020 Algorithm B)."""
    ...

def sample_gbs_pnr(
    state: GaussianState,
    shots: int,
    max_photons: int | None = None,
    seed: int | None = None,
) -> NDArray[np.uintp]:
    """Draw exact PNR Gaussian Boson Samples from `state`."""
    ...

class BosonicMps:
    """Bosonic Matrix Product State simulator for large, weakly entangled CV circuits."""

    def __init__(
        self,
        n_modes: int,
        cutoff: int,
        max_bond: int = 64,
        cutoff_tol: float = 1e-10,
        seed: int | None = None,
    ) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: ModeCircuit,
        cutoff: int | None = None,
        max_bond: int = 64,
        cutoff_tol: float = 1e-10,
        seed: int | None = None,
    ) -> BosonicMps: ...
    def run(self, circuit: ModeCircuit) -> NDArray[np.float64] | None: ...
    @staticmethod
    def run_trajectory(
        circuit: ModeCircuit,
        cutoff: int | None = None,
        max_bond: int = 64,
        cutoff_tol: float = 1e-10,
        seed: int | None = None,
    ) -> tuple[BosonicMps, NDArray[np.float64]]: ...
    @staticmethod
    def sample_circuit(
        circuit: ModeCircuit,
        shots: int,
        cutoff: int | None = None,
        max_bond: int = 64,
        cutoff_tol: float = 1e-10,
        seed: int | None = None,
    ) -> NDArray[np.float64]: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def cutoff(self) -> int: ...
    @property
    def bond_dimensions(self) -> list[int]: ...
    @property
    def max_bond_dim(self) -> int: ...
    def norm_sqr(self) -> float: ...
    def truncation_error(self) -> float: ...
    def amplitude(self, pattern: Sequence[int]) -> complex: ...
    def probability(self, pattern: Sequence[int]) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def mean_x(self, mode: int) -> float: ...
    def mean_p(self, mode: int) -> float: ...
    def rotation(self, phi: float, mode: int) -> BosonicMps: ...
    def displace(self, r: float, phi: float, mode: int) -> BosonicMps: ...
    def squeeze(self, r: float, phi: float, mode: int) -> BosonicMps: ...
    def quadratic_phase(self, s: float, mode: int) -> BosonicMps: ...
    def cubic_phase(self, gamma: float, mode: int) -> BosonicMps: ...
    def kerr(self, kappa: float, mode: int) -> BosonicMps: ...
    def beam_splitter(self, theta: float, phi: float, a: int, b: int) -> BosonicMps: ...
    def two_mode_squeeze(self, r: float, phi: float, a: int, b: int) -> BosonicMps: ...
    def cx(self, s: float, a: int, b: int) -> BosonicMps: ...
    def cz(self, s: float, a: int, b: int) -> BosonicMps: ...
    def cross_kerr(self, kappa: float, a: int, b: int) -> BosonicMps: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> BosonicMps: ...
    def measure_photons(self, mode: int) -> int: ...
    def measure_threshold(self, mode: int) -> bool: ...
    def measure_homodyne(self, phi: float, mode: int) -> float: ...
    def measure_heterodyne(self, mode: int) -> tuple[float, float]: ...
    def to_mps(self) -> MPS:
        """Convert to a unified `MPS` (`dims = [cutoff] * n_modes`) for DMRG, TDVP, and MPO ops."""
        ...
    @staticmethod
    def from_mps(
        mps: MPS,
        max_bond: int = 64,
        cutoff_tol: float = 1e-10,
        seed: int | None = None,
    ) -> BosonicMps:
        """Construct a `BosonicMps` from a uniform-dimension `MPS`."""
        ...
    def __repr__(self) -> str: ...

CvState = (
    GaussianState
    | GaussianMixture
    | FixedNFockState
    | FockState
    | FockDensityMatrix
    | BosonicMps
)

class CvPlan:
    """Automatic backend selection output from `plan_circuit`."""

    @property
    def backend(self) -> str: ...
    @property
    def reason(self) -> str: ...
    @property
    def cutoff(self) -> int | None: ...
    @property
    def max_bond(self) -> int | None: ...
    @property
    def window_width(self) -> int | None: ...
    @property
    def tolerance(self) -> float: ...
    def run(self, circuit: ModeCircuit, seed: int | None = None) -> CvState:
        """Execute a measurement-free `ModeCircuit` using this plan."""
        ...
    def sample(
        self, circuit: ModeCircuit, shots: int, seed: int | None = None
    ) -> NDArray[np.float64]:
        """Sample `shots` trajectories from `circuit` using this plan."""
        ...
    def __repr__(self) -> str: ...

def plan_circuit(
    circuit: ModeCircuit,
    cutoff: int | None = None,
    max_bond: int = 64,
    tolerance: float = 1e-6,
    sampling: bool = False,
    prefer_backend: str | None = None,
) -> CvPlan:
    """Choose the fastest appropriate CV backend for `circuit`."""
    ...

def run_cv(
    circuit: ModeCircuit,
    *,
    cutoff: int | None = None,
    max_bond: int = 64,
    tolerance: float = 1e-6,
    prefer_backend: str | None = None,
    seed: int | None = None,
) -> CvState:
    """Automatically plan and execute a measurement-free `ModeCircuit`."""
    ...

def sample_cv(
    circuit: ModeCircuit,
    shots: int,
    *,
    cutoff: int | None = None,
    max_bond: int = 64,
    tolerance: float = 1e-6,
    prefer_backend: str | None = None,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Automatically plan and sample `shots` trajectories from a `ModeCircuit`."""
    ...

class GpuFockState:
    """Cutoff Fock statevector resident in Vulkan GPU VRAM (requires the `gpu` feature)."""

    def __init__(self, n_modes: int, cutoff: int) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: ModeCircuit, cutoff: int | None = None
    ) -> GpuFockState: ...
    def run(self, circuit: ModeCircuit) -> None: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def cutoff(self) -> int: ...
    def amplitudes(self) -> NDArray[np.complex128]: ...
    def probabilities(self) -> NDArray[np.float64]: ...
    def norm_sqr(self) -> float: ...
    def truncation_error(self) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def rotation(self, phi: float, mode: int) -> GpuFockState: ...
    def displace(self, r: float, phi: float, mode: int) -> GpuFockState: ...
    def squeeze(self, r: float, phi: float, mode: int) -> GpuFockState: ...
    def quadratic_phase(self, s: float, mode: int) -> GpuFockState: ...
    def cubic_phase(self, gamma: float, mode: int) -> GpuFockState: ...
    def kerr(self, kappa: float, mode: int) -> GpuFockState: ...
    def beam_splitter(self, theta: float, phi: float, a: int, b: int) -> GpuFockState: ...
    def two_mode_squeeze(self, r: float, phi: float, a: int, b: int) -> GpuFockState: ...
    def cx(self, s: float, a: int, b: int) -> GpuFockState: ...
    def cz(self, s: float, a: int, b: int) -> GpuFockState: ...
    def cross_kerr(self, kappa: float, a: int, b: int) -> GpuFockState: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> GpuFockState: ...
    def __repr__(self) -> str: ...

class HybridCircuit:
    """Hybrid circuit on `n_qubits` qubits and `n_modes` qumodes."""

    def __init__(self, n_qubits: int, n_modes: int) -> None: ...
    @property
    def n_qubits(self) -> int: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def n_parameters(self) -> int: ...
    @property
    def n_results(self) -> int: ...
    @property
    def is_unitary(self) -> bool: ...
    def parameter(self) -> Parameter: ...
    def parameters(self, n: int) -> list[Parameter]: ...
    def bind(self, values: Sequence[float]) -> HybridCircuit: ...
    def set_mode_input(self, mode: int, state: ModeState) -> HybridCircuit: ...
    def h(self, qubit: int) -> HybridCircuit: ...
    def x(self, qubit: int) -> HybridCircuit: ...
    def y(self, qubit: int) -> HybridCircuit: ...
    def z(self, qubit: int) -> HybridCircuit: ...
    def s(self, qubit: int) -> HybridCircuit: ...
    def sdg(self, qubit: int) -> HybridCircuit: ...
    def t(self, qubit: int) -> HybridCircuit: ...
    def tdg(self, qubit: int) -> HybridCircuit: ...
    def p(self, lam: CvArg, qubit: int) -> HybridCircuit: ...
    def rx(self, theta: CvArg, qubit: int) -> HybridCircuit: ...
    def ry(self, theta: CvArg, qubit: int) -> HybridCircuit: ...
    def rz(self, theta: CvArg, qubit: int) -> HybridCircuit: ...
    def cx_qubit(self, control: int, target: int) -> HybridCircuit: ...
    def cz_qubit(self, a: int, b: int) -> HybridCircuit: ...
    def swap_qubit(self, a: int, b: int) -> HybridCircuit: ...
    def rotation(self, phi: CvArg, mode: int) -> HybridCircuit: ...
    def displace(self, r: CvArg, phi: CvArg, mode: int) -> HybridCircuit: ...
    def squeeze(self, r: CvArg, phi: CvArg, mode: int) -> HybridCircuit: ...
    def quadratic_phase(self, s: CvArg, mode: int) -> HybridCircuit: ...
    def cubic_phase(self, gamma: CvArg, mode: int) -> HybridCircuit: ...
    def kerr(self, kappa: CvArg, mode: int) -> HybridCircuit: ...
    def snap(self, phases: Sequence[float], mode: int) -> HybridCircuit: ...
    def beam_splitter(self, theta: CvArg, phi: CvArg, a: int, b: int) -> HybridCircuit: ...
    def two_mode_squeeze(self, r: CvArg, phi: CvArg, a: int, b: int) -> HybridCircuit: ...
    def cx_mode(self, s: CvArg, a: int, b: int) -> HybridCircuit: ...
    def cz_mode(self, s: CvArg, a: int, b: int) -> HybridCircuit: ...
    def cross_kerr(self, kappa: CvArg, a: int, b: int) -> HybridCircuit: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> HybridCircuit: ...
    def conditional_displace(
        self, r: CvArg, phi: CvArg, qubit: int, mode: int
    ) -> HybridCircuit: ...
    def conditional_rotation(self, theta: CvArg, qubit: int, mode: int) -> HybridCircuit: ...
    def conditional_squeeze(
        self, r: CvArg, phi: CvArg, qubit: int, mode: int
    ) -> HybridCircuit: ...
    def conditional_snap(
        self, phases: Sequence[float], qubit: int, mode: int
    ) -> HybridCircuit: ...
    def conditional_beam_splitter(
        self, theta: CvArg, phi: CvArg, qubit: int, a: int, b: int
    ) -> HybridCircuit: ...
    def jaynes_cummings(
        self, theta: CvArg, phi: CvArg, qubit: int, mode: int
    ) -> HybridCircuit: ...
    def anti_jaynes_cummings(
        self, theta: CvArg, phi: CvArg, qubit: int, mode: int
    ) -> HybridCircuit: ...
    def apply_channel(self, channel: CvChannel, mode: int) -> HybridCircuit: ...
    def apply_qubit_channel(
        self, channel: Channel, qubits: Sequence[int]
    ) -> HybridCircuit: ...
    def measure_qubit(self, qubit: int) -> Measured: ...
    def measure_photons(self, mode: int) -> Measured: ...
    def measure_threshold(self, mode: int) -> Measured: ...
    def measure_homodyne(self, phi: CvArg, mode: int) -> Measured: ...
    def __repr__(self) -> str: ...

class HybridState:
    """Mixed-radix statevector on `n_qubits` qubits and `n_modes` qumodes."""

    def __init__(
        self, n_qubits: int, n_modes: int, cutoff: int, seed: int | None = None
    ) -> None: ...
    @staticmethod
    def from_circuit(
        circuit: HybridCircuit, cutoff: int | None = None, seed: int | None = None
    ) -> HybridState: ...
    def run(self, circuit: HybridCircuit) -> NDArray[np.float64] | None: ...
    @staticmethod
    def run_trajectory(
        circuit: HybridCircuit, cutoff: int | None = None, seed: int | None = None
    ) -> tuple[HybridState, NDArray[np.float64]]: ...
    @staticmethod
    def sample_circuit(
        circuit: HybridCircuit,
        shots: int,
        cutoff: int | None = None,
        seed: int | None = None,
    ) -> NDArray[np.float64]: ...
    @property
    def n_qubits(self) -> int: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def cutoff(self) -> int: ...
    def amplitudes(self) -> NDArray[np.complex128]: ...
    def probabilities(self) -> NDArray[np.float64]: ...
    def amplitude(self, qubit_bits: int, pattern: Sequence[int]) -> complex: ...
    def probability(self, qubit_bits: int, pattern: Sequence[int]) -> float: ...
    def norm_sqr(self) -> float: ...
    def truncation_error(self) -> float: ...
    def qubit_prob_one(self, qubit: int) -> float: ...
    def qubit_z(self, qubit: int) -> float: ...
    def qubit_x(self, qubit: int) -> float: ...
    def qubit_y(self, qubit: int) -> float: ...
    def mean_photons(self, mode: int) -> float: ...
    def mean_x(self, mode: int) -> float: ...
    def mean_p(self, mode: int) -> float: ...
    def h(self, qubit: int) -> HybridState: ...
    def x(self, qubit: int) -> HybridState: ...
    def y(self, qubit: int) -> HybridState: ...
    def z(self, qubit: int) -> HybridState: ...
    def s(self, qubit: int) -> HybridState: ...
    def sdg(self, qubit: int) -> HybridState: ...
    def t(self, qubit: int) -> HybridState: ...
    def tdg(self, qubit: int) -> HybridState: ...
    def p(self, lam: float, qubit: int) -> HybridState: ...
    def rx(self, theta: float, qubit: int) -> HybridState: ...
    def ry(self, theta: float, qubit: int) -> HybridState: ...
    def rz(self, theta: float, qubit: int) -> HybridState: ...
    def cx_qubit(self, control: int, target: int) -> HybridState: ...
    def cz_qubit(self, a: int, b: int) -> HybridState: ...
    def swap_qubit(self, a: int, b: int) -> HybridState: ...
    def rotation(self, phi: float, mode: int) -> HybridState: ...
    def displace(self, r: float, phi: float, mode: int) -> HybridState: ...
    def squeeze(self, r: float, phi: float, mode: int) -> HybridState: ...
    def quadratic_phase(self, s: float, mode: int) -> HybridState: ...
    def cubic_phase(self, gamma: float, mode: int) -> HybridState: ...
    def kerr(self, kappa: float, mode: int) -> HybridState: ...
    def snap(self, phases: Sequence[float], mode: int) -> HybridState: ...
    def beam_splitter(self, theta: float, phi: float, a: int, b: int) -> HybridState: ...
    def two_mode_squeeze(self, r: float, phi: float, a: int, b: int) -> HybridState: ...
    def cx_mode(self, s: float, a: int, b: int) -> HybridState: ...
    def cz_mode(self, s: float, a: int, b: int) -> HybridState: ...
    def cross_kerr(self, kappa: float, a: int, b: int) -> HybridState: ...
    def passive(self, modes: Sequence[int], matrix: ComplexMatrix) -> HybridState: ...
    def conditional_displace(
        self, r: float, phi: float, qubit: int, mode: int
    ) -> HybridState: ...
    def conditional_rotation(self, theta: float, qubit: int, mode: int) -> HybridState: ...
    def conditional_squeeze(
        self, r: float, phi: float, qubit: int, mode: int
    ) -> HybridState: ...
    def conditional_snap(
        self, phases: Sequence[float], qubit: int, mode: int
    ) -> HybridState: ...
    def conditional_beam_splitter(
        self, theta: float, phi: float, qubit: int, a: int, b: int
    ) -> HybridState: ...
    def jaynes_cummings(
        self, theta: float, phi: float, qubit: int, mode: int
    ) -> HybridState: ...
    def anti_jaynes_cummings(
        self, theta: float, phi: float, qubit: int, mode: int
    ) -> HybridState: ...
    def measure_qubit(self, qubit: int) -> bool: ...
    def postselect_qubit(self, qubit: int, outcome: bool) -> float: ...
    def measure_photons(self, mode: int) -> int: ...
    def measure_threshold(self, mode: int) -> bool: ...
    def measure_homodyne(self, phi: float, mode: int) -> float: ...
    def apply_channel(self, channel: CvChannel, mode: int) -> HybridState: ...
    def apply_qubit_channel(self, channel: Channel, qubits: Sequence[int]) -> int: ...
    def to_statevector(self) -> Statevector:
        """Convert to a unified mixed-dimension `Statevector` (`dims = [2]*n_qubits + [cutoff]*n_modes`)."""
        ...
    def __repr__(self) -> str: ...

def permanent_gpu(matrix: ComplexMatrix) -> complex:
    """Compute the exact double-precision permanent on the Vulkan GPU (requires the `gpu` feature)."""
    ...

def sample_gbs_threshold(
    state: GaussianState,
    shots: int,
    seed: int | None = None,
) -> NDArray[np.bool_]:
    """Draw exact threshold-detector Gaussian Boson Samples from `state`."""
    ...

def pseudo_pnr(
    samples: NDArray[Any] | Sequence[Sequence[int]],
    n_detectors: int,
    efficiency: float = 1.0,
    seed: int | None = None,
) -> NDArray[np.uintp]:
    """Convert photon-number samples to multiplexed threshold-detector click counts.

    Each photon survives with probability `efficiency` and routes uniformly onto
    `n_detectors` threshold detectors per mode. Returns shape `(shots, n_modes)`.
    """
    ...

def time_bin_interferometer(
    n_modes: int,
    loop_lengths: Sequence[int],
    thetas: Sequence[float],
    loop_phases: Sequence[float] | None = None,
    bs_loss: float = 0.0,
    input_loss: float = 0.0,
    detector_efficiency: float = 1.0,
    input_state: Sequence[ModeState | int] | None = None,
    measure: str | None = "photons",
) -> ModeCircuit:
    """Build a multi-loop time-bin interferometer `ModeCircuit`.

    Applies a cascade of beam splitters `BS(θ, φ)` on `(i, i + L)` for each loop
    length `L` in `loop_lengths`, with optional optical losses and terminal
    measurements (`"photons"`, `"threshold"`, or `"none"` / `None`).
    """
    ...

def time_bin_unitary(
    n_modes: int,
    loop_lengths: Sequence[int],
    thetas: Sequence[float],
    loop_phases: Sequence[float] | None = None,
    bs_loss: float = 0.0,
    input_loss: float = 0.0,
    detector_efficiency: float = 1.0,
) -> NDArray[np.complex128]:
    """Compute the `n_modes × n_modes` transfer matrix of a multi-loop TBI.

    Returns a unitary matrix when lossless, or a lossy contraction (`U†U ≼ I`)
    directly compatible with `BosonSampler` and `boson_sample`.
    """
    ...

class Operator:
    """General physics-agnostic linear operator on a discrete Hilbert space of
    local dimensions `dims = [d_0, d_1, ...]`.

    Compiles lazily to a norm-balanced sparse `MPO` for MPS/DMRG/TDVP, or
    to a qubit `PauliSum` via exact factorized Binary/Gray FWHT for hardware
    Trotter circuits and `GpuStatevector`.
    """

    @staticmethod
    def from_terms(
        dims: Sequence[int],
        one_site_ops: Any = None,
        local_chains: Sequence[Any] | None = None,
    ) -> Operator:
        """Construct an `Operator` from per-site 1-site operators and multi-site chains."""
        ...

    @staticmethod
    def from_pauli_sum(pauli_sum: PauliSum, n_qubits: int | None = None) -> Operator:
        """Wrap a qubit `PauliSum` as an `Operator`."""
        ...

    @staticmethod
    def from_mpo(mpo: MPO) -> Operator:
        """Wrap a pre-built `MPO` as an `Operator`."""
        ...

    @staticmethod
    def from_sparse(sparse: SparseOperator) -> Operator:
        """Wrap a qubit `SparseOperator` as an `Operator`."""
        ...

    @property
    def dims(self) -> list[int]: ...
    @property
    def n_sites(self) -> int: ...
    @property
    def is_qubit(self) -> bool: ...
    @property
    def is_real(self) -> bool: ...
    def qubit_layout(self) -> list[list[int]]:
        """Qubit indices assigned to each site when compiling to a qubit `PauliSum`."""
        ...

    def to_mpo(
        self, compress_tol: float = 1e-12, max_bond: int | None = None
    ) -> MPO:
        """Compile this operator to a norm-balanced, sparse `MPO`."""
        ...

    def to_pauli_sum(
        self, encoding: Encoding = "binary", tol: float = 1e-12
    ) -> PauliSum:
        """Compile this Hermitian operator to a qubit `PauliSum` via exact Binary/Gray FWHT."""
        ...

    def to_matrix(
        self, order: Literal["lsb", "msb"] = "lsb"
    ) -> NDArray[np.float64] | NDArray[np.complex128]:
        """Expand this operator into a dense `(D, D)` matrix (`order="lsb"` default, or `"msb"`)."""
        ...

    def trotter_qubit_circuit(
        self,
        time: float,
        steps: int = 1,
        order: int = 2,
        encoding: Encoding = "binary",
    ) -> Circuit:
        """Build a Trotterized pure-qubit `Circuit` approximating `exp(-i H time)`."""
        ...

    def __repr__(self) -> str: ...

class MPO:
    """Open-boundary mixed-dimension Matrix Product Operator (`MPO`).

    Each site `i` acts on a local Hilbert space of dimension `d_i`. Nonzero
    entries are stored sparsely so effective Hamiltonian contractions skip zero
    MPO blocks.
    """

    def __init__(self, tensors: Sequence[NDArray[Any]]) -> None: ...
    @staticmethod
    def from_tensors(tensors: Sequence[NDArray[Any]]) -> MPO:
        """Construct an `MPO` from per-site 4D arrays `(wL, wR, d_i, d_i)`."""
        ...

    @staticmethod
    def from_local_terms(
        dims: Sequence[int],
        one_site_ops: Any = None,
        local_chains: Sequence[Any] | None = None,
        compress_tol: float = 1e-12,
        max_bond: int | None = None,
    ) -> MPO:
        """Build a norm-balanced, QR+SVD-compressed `MPO` from local terms."""
        ...

    def compress(self, tol: float = 1e-12, max_bond: int | None = None) -> MPO:
        """Return a norm-balanced, QR+SVD-compressed copy of this MPO."""
        ...

    @property
    def n_sites(self) -> int: ...
    @property
    def site_dims(self) -> list[int]: ...
    @property
    def dims(self) -> list[int]: ...
    @property
    def bond_dimensions(self) -> list[int]: ...
    @property
    def max_bond(self) -> int: ...
    @property
    def is_real(self) -> bool: ...
    @property
    def nnz(self) -> int: ...
    def to_tensors(self) -> list[NDArray[np.float64] | NDArray[np.complex128]]: ...
    def to_matrix(
        self, order: Literal["lsb", "msb"] = "lsb"
    ) -> NDArray[np.float64] | NDArray[np.complex128]: ...
    def copy(self) -> MPO: ...
    def __copy__(self) -> MPO: ...
    def __deepcopy__(self, memo: Any) -> MPO: ...
    def __len__(self) -> int: ...
    def __repr__(self) -> str: ...
