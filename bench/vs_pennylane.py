"""Benchmark ketrs against PennyLane (2.0 / 0.38+) and Stim across:

  1. Statevector HEA forward expectation values
  2. Adjoint gradients on TFIM Hamiltonians
  3. Multi-observable Jacobians
  4. Batched parameter gradients
  5. Stabilizer / Clifford sampling (noiseless & noisy vs default.clifford and raw Stim)
  6. Lossless circuit optimization (QFT + QFT†)
  7. FTQC resource estimation (100k-step compressed Trotter)
  8. Clifford+T synthesis (pure-Rust Ross-Selinger gridsynth vs PennyLane gridsynth)

Usage:
    python bench/vs_pennylane.py [--quick] [--only sv,grad,jac,batch,stab,opt,est,gridsynth]

Optional baselines (`pennylane2` / `pennylane`, `pennylane-lightning`, `jax`, `stim`)
are detected automatically; missing baselines are skipped cleanly.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

import ketrs

# Prefer PennyLane 2.0 (`pennylane2`) when installed, otherwise `pennylane`.
qml = None
qml_name = None
for _mod in ("pennylane2", "pennylane"):
    try:
        qml = __import__(_mod)
        qml_name = _mod
        break
    except ImportError:
        pass

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
except ImportError:
    jax = None
    jnp = None

try:
    import stim
except ImportError:
    stim = None


def bench(fn, *, warmup: int = 1, repeats: int = 5) -> float:
    for _ in range(warmup):
        res = fn()
        if jax is not None and hasattr(res, "block_until_ready"):
            res.block_until_ready()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        if jax is not None and hasattr(res, "block_until_ready"):
            res.block_until_ready()
        best = min(best, time.perf_counter() - t0)
    return best


def fmt_ms(sec: float) -> str:
    if sec < 1e-3:
        return f"{sec * 1e6:7.1f} µs"
    if sec < 1.0:
        return f"{sec * 1e3:7.2f} ms"
    return f"{sec:7.3f}  s"


def build_hea_ketrs(n: int, layers: int) -> ketrs.Circuit:
    c = ketrs.Circuit(n)
    params = c.parameters(2 * n * layers)
    idx = 0
    for _ in range(layers):
        for q in range(n):
            c.ry(params[idx], q)
            idx += 1
            c.rz(params[idx], q)
            idx += 1
        for q in range(n - 1):
            c.cx(q, q + 1)
    return c


def build_tfim_ketrs(n: int) -> ketrs.PauliSum:
    terms = []
    for i in range(n - 1):
        label = ["I"] * n
        label[n - 1 - i] = "Z"
        label[n - 2 - i] = "Z"
        terms.append(("".join(label), -1.0))
    for i in range(n):
        label = ["I"] * n
        label[n - 1 - i] = "X"
        terms.append(("".join(label), -0.5))
    return ketrs.PauliSum(terms)


def build_tfim_pl(n: int):
    coeffs = [-1.0] * (n - 1) + [-0.5] * n
    ops = [qml.PauliZ(i) @ qml.PauliZ(i + 1) for i in range(n - 1)] + [
        qml.PauliX(i) for i in range(n)
    ]
    return qml.Hamiltonian(coeffs, ops)


def pl_hea_ops(n: int, layers: int, theta) -> None:
    idx = 0
    for _ in range(layers):
        for q in range(n):
            qml.RY(theta[idx], wires=q)
            idx += 1
            qml.RZ(theta[idx], wires=q)
            idx += 1
        for q in range(n - 1):
            qml.CNOT(wires=[q, q + 1])


def _pl_device(n: int):
    for dev_name in ("lightning.qubit", "default.qubit"):
        try:
            return qml.device(dev_name, wires=n), dev_name
        except Exception:
            continue
    raise RuntimeError("No PennyLane statevector device available")


def run_sv(quick: bool) -> None:
    print("\n=== 1. Statevector HEA Forward (L=8, TFIM expval) ===")
    sizes = [12, 16] if quick else [12, 16, 20, 22]
    layers = 8
    rng = np.random.default_rng(42)

    for n in sizes:
        theta = rng.uniform(-math.pi, math.pi, size=2 * n * layers)
        kc = build_hea_ketrs(n, layers)
        kh = build_tfim_ketrs(n)
        bound = kc.bind(theta)
        k_val = ketrs.Statevector.from_circuit(bound).expectation(kh)
        repeats = 5 if n <= 16 else 3
        t_k = bench(lambda: ketrs.Statevector.from_circuit(bound).expectation(kh), repeats=repeats)

        if qml is not None:
            dev, dev_name = _pl_device(n)
            pl_h = build_tfim_pl(n)

            @qml.qnode(dev)
            def qnode(x):
                pl_hea_ops(n, layers, x)
                return qml.expval(pl_h)

            p_val = float(qnode(theta))
            assert abs(k_val - p_val) < 1e-9, f"mismatch {k_val} vs {p_val}"
            t_p = bench(lambda: float(qnode(theta)), repeats=repeats)
            print(
                f"  n={n:2d}  ketrs={fmt_ms(t_k)}  {dev_name}={fmt_ms(t_p)}  "
                f"speedup={t_p / t_k:6.1f}x"
            )
        else:
            print(f"  n={n:2d}  ketrs={fmt_ms(t_k)}")


def run_grad(quick: bool) -> None:
    print("\n=== 2. Adjoint Gradient (HEA L=8, TFIM Hamiltonian) ===")
    sizes = [12, 16] if quick else [12, 16, 20]
    layers = 8
    rng = np.random.default_rng(7)

    for n in sizes:
        theta = rng.uniform(-math.pi, math.pi, size=2 * n * layers)
        kc = build_hea_ketrs(n, layers)
        kh = build_tfim_ketrs(n)
        sv0 = ketrs.Statevector(n)
        k_val, k_grad = sv0.expectation_gradient(kc, theta, kh)
        repeats = 5 if n <= 16 else 3
        t_k = bench(lambda: sv0.expectation_gradient(kc, theta, kh), repeats=repeats)

        if qml is not None and jax is not None:
            dev, dev_name = _pl_device(n)
            pl_h = build_tfim_pl(n)

            @qml.qnode(dev, diff_method="adjoint")
            def qnode(x):
                pl_hea_ops(n, layers, x)
                return qml.expval(pl_h)

            j_theta = jnp.asarray(theta)
            vg = jax.value_and_grad(qnode)
            p_val, p_grad = vg(j_theta)
            assert abs(float(p_val) - k_val) < 1e-9
            assert np.max(np.abs(np.asarray(p_grad) - k_grad)) < 1e-9
            t_p = bench(lambda: vg(j_theta), repeats=repeats)
            print(
                f"  n={n:2d}  ketrs={fmt_ms(t_k)}  {dev_name}+jax={fmt_ms(t_p)}  "
                f"speedup={t_p / t_k:6.1f}x"
            )
        else:
            print(f"  n={n:2d}  ketrs={fmt_ms(t_k)}")


def run_jac(quick: bool) -> None:
    print("\n=== 3. Multi-Observable Jacobian ===")
    configs = [(14, 6, 10)] if quick else [(14, 6, 10), (18, 6, 8)]
    rng = np.random.default_rng(11)

    for n, layers, m in configs:
        theta = rng.uniform(-math.pi, math.pi, size=2 * n * layers)
        kc = build_hea_ketrs(n, layers)
        k_obs = []
        for i in range(m):
            label = ["I"] * n
            label[n - 1 - (i % n)] = "Z"
            label[n - 1 - ((i + 1) % n)] = "Z"
            k_obs.append("".join(label))
        sv0 = ketrs.Statevector(n)
        k_vals, k_jac = sv0.expectation_gradient(kc, theta, k_obs)
        repeats = 5 if n <= 14 else 3
        t_k = bench(lambda: sv0.expectation_gradient(kc, theta, k_obs), repeats=repeats)

        if qml is not None and jax is not None:
            dev, dev_name = _pl_device(n)

            @qml.qnode(dev, diff_method="adjoint")
            def qnode(x):
                pl_hea_ops(n, layers, x)
                return [qml.expval(qml.PauliZ(i % n) @ qml.PauliZ((i + 1) % n)) for i in range(m)]

            j_theta = jnp.asarray(theta)
            jac_fn = jax.jacrev(lambda x: jnp.asarray(qnode(x)))
            p_jac = np.asarray(jac_fn(j_theta))
            assert np.max(np.abs(p_jac - k_jac)) < 1e-9
            t_p = bench(lambda: jac_fn(j_theta), repeats=repeats)
            print(
                f"  n={n:2d}, M={m:2d}  ketrs={fmt_ms(t_k)}  {dev_name}+jax={fmt_ms(t_p)}  "
                f"speedup={t_p / t_k:6.1f}x"
            )
        else:
            print(f"  n={n:2d}, M={m:2d}  ketrs={fmt_ms(t_k)}")


def run_batch(quick: bool) -> None:
    print("\n=== 4. Batched Parameter Gradient (n=14, L=6, B=16) ===")
    n, layers, b = (12, 4, 8) if quick else (14, 6, 16)
    rng = np.random.default_rng(19)
    batch = rng.uniform(-math.pi, math.pi, size=(b, 2 * n * layers))
    kc = build_hea_ketrs(n, layers)
    kh = build_tfim_ketrs(n)
    sv0 = ketrs.Statevector(n)
    k_vals, k_grads = sv0.expectation_gradient(kc, batch, kh)
    t_k = bench(lambda: sv0.expectation_gradient(kc, batch, kh), repeats=3)

    if qml is not None and jax is not None:
        dev, dev_name = _pl_device(n)
        pl_h = build_tfim_pl(n)

        @qml.qnode(dev, diff_method="adjoint")
        def qnode(x):
            pl_hea_ops(n, layers, x)
            return qml.expval(pl_h)

        vg = jax.value_and_grad(qnode)
        j_batch = [jnp.asarray(row) for row in batch]

        def pl_batch():
            out_v, out_g = [], []
            for row in j_batch:
                v, g = vg(row)
                out_v.append(float(v))
                out_g.append(np.asarray(g))
            return np.asarray(out_v), np.asarray(out_g)

        p_vals, p_grads = pl_batch()
        assert np.max(np.abs(p_vals - k_vals)) < 1e-9
        assert np.max(np.abs(p_grads - k_grads)) < 1e-9
        t_p = bench(pl_batch, repeats=3)
        print(
            f"  n={n:2d}, B={b:2d}  ketrs={fmt_ms(t_k)}  {dev_name}+jax={fmt_ms(t_p)}  "
            f"speedup={t_p / t_k:6.1f}x"
        )
    else:
        print(f"  n={n:2d}, B={b:2d}  ketrs={fmt_ms(t_k)}")


def build_random_clifford(n: int, depth: int, seed: int):
    rng = np.random.default_rng(seed)
    gates = []
    for d in range(depth):
        for q in range(n):
            g = int(rng.integers(0, 3))
            gates.append((("h", "s", "x")[g], q))
        start = d % 2
        for q in range(start, n - 1, 2):
            gates.append(("cx", q, q + 1))
    return gates


def run_stab(quick: bool) -> None:
    print("\n=== 5. Stabilizer Sampling (10,000 shots) ===")
    shots = 10_000
    configs = (
        [(100, 20, 0.0), (100, 20, 1e-3)]
        if quick
        else [(100, 20, 0.0), (100, 20, 1e-3), (500, 20, 0.0), (1000, 10, 0.0)]
    )

    for n, depth, p_noise in configs:
        m_meas = min(n, 16)
        gates = build_random_clifford(n, depth, seed=100 + n)
        kc = ketrs.Circuit(n, m_meas)
        for item in gates:
            if item[0] == "h":
                kc.h(item[1])
            elif item[0] == "s":
                kc.s(item[1])
            elif item[0] == "x":
                kc.x(item[1])
            else:
                kc.cx(item[1], item[2])
        for q in range(m_meas):
            kc.measure(q, q)

        noise = (
            ketrs.NoiseModel(
                one_qubit=ketrs.Channel.depolarizing(p_noise, n_qubits=1),
                two_qubit=ketrs.Channel.depolarizing(p_noise, n_qubits=2),
            )
            if p_noise > 0
            else None
        )
        t_k = bench(
            lambda: ketrs.StabilizerState(n, seed=0).sample_circuit(kc, shots=shots, noise=noise),
            repeats=5,
        )

        parts = [f"n={n:4d}, d={depth:2d}, p={p_noise:<5g}  ketrs={fmt_ms(t_k)}"]

        if stim is not None:
            sc = stim.Circuit()
            for item in gates:
                if item[0] == "h":
                    sc.append("H", [item[1]])
                    if p_noise > 0:
                        sc.append("DEPOLARIZE1", [item[1]], p_noise)
                elif item[0] == "s":
                    sc.append("S", [item[1]])
                    if p_noise > 0:
                        sc.append("DEPOLARIZE1", [item[1]], p_noise)
                elif item[0] == "x":
                    sc.append("X", [item[1]])
                    if p_noise > 0:
                        sc.append("DEPOLARIZE1", [item[1]], p_noise)
                else:
                    sc.append("CNOT", [item[1], item[2]])
                    if p_noise > 0:
                        sc.append("DEPOLARIZE2", [item[1], item[2]], p_noise)
            sc.append("M", list(range(m_meas)))

            def stim_run():
                sampler = sc.compile_sampler()
                return sampler.sample(shots)

            t_s = bench(stim_run, repeats=5)
            parts.append(f"stim={fmt_ms(t_s)} ({t_s / t_k:5.2f}x)")

        if qml is not None and p_noise == 0.0:
            try:
                dev = qml.device("default.clifford", wires=n)

                @qml.qnode(dev)
                def qnode():
                    for item in gates:
                        if item[0] == "h":
                            qml.Hadamard(wires=item[1])
                        elif item[0] == "s":
                            qml.S(wires=item[1])
                        elif item[0] == "x":
                            qml.PauliX(wires=item[1])
                        else:
                            qml.CNOT(wires=[item[1], item[2]])
                    return qml.sample(wires=range(m_meas))

                t_p = bench(lambda: qml.set_shots(qnode, shots=shots)(), repeats=3)
                parts.append(f"PL={fmt_ms(t_p)} ({t_p / t_k:5.1f}x)")
            except Exception:
                pass

        print("  " + "  ".join(parts))


def run_opt() -> None:
    print("\n=== 6. Circuit Optimization (QFT(10) + QFT(10)†) ===")
    n = 10
    kc = ketrs.library.qft(n)
    kc.extend(ketrs.library.qft(n).inverse())
    opt = kc.optimize(level=3)
    t_k = bench(lambda: kc.optimize(level=3), repeats=10)
    print(f"  ketrs={fmt_ms(t_k)}  (ops: {len(kc)} -> {len(opt)})")

    if qml is not None:
        dev = qml.device("default.qubit", wires=n)

        @qml.compile
        @qml.qnode(dev)
        def qnode():
            qml.QFT(wires=range(n))
            qml.adjoint(qml.QFT)(wires=range(n))
            return qml.state()

        t_p = bench(lambda: qml.workflow.construct_tape(qnode)(), repeats=5)
        tape = qml.workflow.construct_tape(qnode)()
        print(
            f"  {qml_name}.compile={fmt_ms(t_p)}  (ops={len(tape.operations)}, "
            f"speedup={t_p / t_k:6.1f}x)"
        )


def run_est() -> None:
    print("\n=== 7. FTQC Resource Estimation (100k-step Trotter 12q) ===")
    n = 12
    kh = build_tfim_ketrs(n)
    kc = ketrs.Circuit(n).pauli_evolution(kh, time=10.0, steps=100_000, order=2)
    est = kc.estimate_resources(eps=1e-10)
    t_k = bench(lambda: kc.estimate_resources(eps=1e-10), repeats=20)
    print(
        f"  ketrs={fmt_ms(t_k)}  (T count={est.t_count:,}, total={est.total_gates:,})"
    )


def run_gridsynth(quick: bool) -> None:
    print("\n=== 8. Clifford+T Synthesis (10 Rz + 5 CX) ===")
    rng = np.random.default_rng(123)
    angles = rng.uniform(-math.pi, math.pi, size=10)
    kc = ketrs.Circuit(6)
    for i, a in enumerate(angles):
        kc.rz(float(a), i % 6)
        if i < 5:
            kc.cx(i, i + 1)

    epsilons = [1e-4, 1e-6] if quick else [1e-4, 1e-6, 1e-8]
    for eps in epsilons:
        ft = kc.optimize(level=2, basis="clifford+t", eps=eps)
        counts = ft.gate_counts()
        k_t = counts.get("t", 0) + counts.get("tdg", 0)
        t_k = bench(lambda: kc.optimize(level=2, basis="clifford+t", eps=eps), repeats=5)
        line = f"  eps={eps:.0e}  ketrs={fmt_ms(t_k)} ({k_t:4d} T)"

        if qml is not None and hasattr(qml, "clifford_t_decomposition"):
            try:
                ops = [qml.RZ(float(a), wires=i % 6) for i, a in enumerate(angles)]
                for i in range(5):
                    ops.append(qml.CNOT(wires=[i, i + 1]))
                tape = qml.tape.QuantumScript(ops)

                def pl_synth():
                    tapes, _ = qml.clifford_t_decomposition(tape, epsilon=eps, method="gridsynth")
                    return tapes[0]

                res_tape = pl_synth()
                p_t = sum(1 for o in res_tape.operations if o.name in ("T", "Adjoint(T)"))
                t_p = bench(pl_synth, repeats=3)
                line += f"  PL gridsynth={fmt_ms(t_p)} ({p_t:4d} T)  speedup={t_p / t_k:5.1f}x"
            except Exception:
                pass
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ketrs vs PennyLane & Stim")
    parser.add_argument("--quick", action="store_true", help="Run smaller sizes for a quick check")
    parser.add_argument(
        "--only",
        type=str,
        default="sv,grad,jac,batch,stab,opt,est,gridsynth",
        help="Comma-separated subset of benchmarks to run",
    )
    args = parser.parse_args()
    selected = {s.strip() for s in args.only.split(",") if s.strip()}

    print(
        f"ketrs benchmark  |  PennyLane={qml_name or 'absent'}  "
        f"JAX={'yes' if jax else 'no'}  Stim={'yes' if stim else 'no'}"
    )
    if "sv" in selected:
        run_sv(args.quick)
    if "grad" in selected:
        run_grad(args.quick)
    if "jac" in selected:
        run_jac(args.quick)
    if "batch" in selected:
        run_batch(args.quick)
    if "stab" in selected:
        run_stab(args.quick)
    if "opt" in selected:
        run_opt()
    if "est" in selected:
        run_est()
    if "gridsynth" in selected:
        run_gridsynth(args.quick)


if __name__ == "__main__":
    main()
