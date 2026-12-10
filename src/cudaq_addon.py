import warnings

warnings.filterwarnings(
    "ignore",
    message=r"The CUDA-Q `sample` and `observe`",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"cudaq-logical is in preview",
    category=UserWarning,
)
import cudaq
import numpy as np
import time
from qiskit import transpile
from qiskit.quantum_info import Kraus
from qiskit.transpiler import CouplingMap

_CUDAQ_CACHE = {}

# Qiskit gate -> (CUDA-Q noise target gate name, num_controls)
_QISKIT_TO_CUDAQ_NOISE = {
    "x": ("x", 0),
    "y": ("y", 0),
    "z": ("z", 0),
    "h": ("h", 0),
    "s": ("s", 0),
    "sdg": ("sdg", 0),
    "t": ("t", 0),
    "tdg": ("tdg", 0),
    "rx": ("rx", 0),
    "ry": ("ry", 0),
    "rz": ("rz", 0),
    "cx": ("x", 1),
    "cz": ("z", 1),
    "swap": ("swap", 0),
}

_SUPPORTED_GATES = set(_QISKIT_TO_CUDAQ_NOISE.keys())


def _qerror_to_cudaq_channel(qerror):
    """Convert a Qiskit QuantumError to a cudaq.KrausChannel (fixing 2Q endianness)."""
    kraus_ops = [np.asarray(k, dtype=np.complex128) for k in Kraus(qerror).data]
    if kraus_ops and kraus_ops[0].shape == (4, 4):
        # Qiskit uses (q1 ⊗ q0); CUDA-Q expects (q0 ⊗ q1)
        kraus_ops = [
            np.ascontiguousarray(
                k.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4),
                dtype=np.complex128,
            )
            for k in kraus_ops
        ]
    return cudaq.KrausChannel(kraus_ops)


def _convert_qiskit_noise_to_cudaq(qiskit_noise_model):
    """Convert Qiskit QuantumErrors into a cudaq.NoiseModel via Kraus operators."""
    if qiskit_noise_model is None:
        return None

    cq_noise = cudaq.NoiseModel()
    added_any = False

    # 1. Default gate errors (applied to all qubits)
    for gate_name, qerror in getattr(
        qiskit_noise_model, "_default_quantum_errors", {}
    ).items():
        mapping = _QISKIT_TO_CUDAQ_NOISE.get(gate_name)
        if mapping is None:
            continue
        cq_gate, n_ctrl = mapping
        channel = _qerror_to_cudaq_channel(qerror)
        if n_ctrl > 0:
            cq_noise.add_all_qubit_channel(cq_gate, channel, num_controls=n_ctrl)
        else:
            cq_noise.add_all_qubit_channel(cq_gate, channel)
        added_any = True

    # 2. Local qubit-specific gate errors
    for gate_name, qubit_dict in getattr(
        qiskit_noise_model, "_local_quantum_errors", {}
    ).items():
        mapping = _QISKIT_TO_CUDAQ_NOISE.get(gate_name)
        if mapping is None:
            continue
        cq_gate, n_ctrl = mapping
        for qubits, qerror in qubit_dict.items():
            channel = _qerror_to_cudaq_channel(qerror)
            q_list = list(qubits)
            if n_ctrl > 0:
                try:
                    cq_noise.add_channel(
                        cq_gate, q_list[:n_ctrl], q_list[n_ctrl:], channel
                    )
                except TypeError:
                    cq_noise.add_channel(gate_name, q_list, channel)
            else:
                cq_noise.add_channel(cq_gate, q_list, channel)
            added_any = True

    return cq_noise if added_any else None


def _compile_angle_evaluator(angle_exprs, orig_params):
    """Compile fast host-side evaluator for arbitrary Qiskit ParameterExpressions."""
    param_to_idx = {p: i for i, p in enumerate(orig_params)}
    specs = []

    for expr in angle_exprs:
        params = list(getattr(expr, "parameters", ()))
        if len(params) == 0:
            specs.append(("const", float(expr), None, None))
        elif len(params) == 1:
            p_obj = params[0]
            v0 = float(expr.bind({p_obj: 0.0}))
            v1 = float(expr.bind({p_obj: 1.0}))
            v2 = float(expr.bind({p_obj: 2.0}))
            if np.isclose(v2 - v1, v1 - v0, atol=1e-12):
                specs.append(("linear", param_to_idx[p_obj], v1 - v0, v0))
            else:
                specs.append(("general", expr, [p_obj], [param_to_idx[p_obj]]))
        else:
            idxs = [param_to_idx[p] for p in params]
            specs.append(("general", expr, params, idxs))

    def evaluate(param_sets_arr):
        n_rows = len(param_sets_arr)
        out = np.empty((n_rows, len(specs)), dtype=np.float64)
        for col, (kind, a, b, c) in enumerate(specs):
            if kind == "const":
                out[:, col] = a
            elif kind == "linear":
                out[:, col] = param_sets_arr[:, a] * b + c
            else:
                expr, params, idxs = a, b, c
                out[:, col] = [
                    float(expr.bind({p: float(row[i]) for p, i in zip(params, idxs)}))
                    for row in param_sets_arr
                ]
        return out

    return evaluate


def _build_cudaq_kernel(clean_qc, orig_params):
    """Build a parameterized cudaq.Kernel taking pre-evaluated gate angles."""
    n_qubits = clean_qc.num_qubits
    kernel, angles = cudaq.make_kernel(list)
    q = kernel.qalloc(n_qubits)

    angle_exprs = []

    for inst in clean_qc.data:
        name = inst.operation.name
        if name in ("barrier", "id"):
            continue
        if name not in _SUPPORTED_GATES:
            raise ValueError(f"Unsupported gate for CUDA-Q translation: {name}")

        q_indices = [clean_qc.find_bit(qb).index for qb in inst.qubits]

        if inst.operation.params:
            p_expr = inst.operation.params[0]
            if hasattr(p_expr, "parameters") and len(p_expr.parameters) > 0:
                angle_val = angles[len(angle_exprs)]
                angle_exprs.append(p_expr)
            else:
                angle_val = float(p_expr)

            if name == "rx":
                kernel.rx(angle_val, q[q_indices[0]])
            elif name == "ry":
                kernel.ry(angle_val, q[q_indices[0]])
            elif name == "rz":
                kernel.rz(angle_val, q[q_indices[0]])
        else:
            if name == "x":
                kernel.x(q[q_indices[0]])
            elif name == "y":
                kernel.y(q[q_indices[0]])
            elif name == "z":
                kernel.z(q[q_indices[0]])
            elif name == "h":
                kernel.h(q[q_indices[0]])
            elif name == "s":
                kernel.s(q[q_indices[0]])
            elif name == "sdg":
                kernel.sdg(q[q_indices[0]])
            elif name == "t":
                kernel.t(q[q_indices[0]])
            elif name == "tdg":
                kernel.tdg(q[q_indices[0]])
            elif name == "cx":
                kernel.cx(q[q_indices[0]], q[q_indices[1]])
            elif name == "cz":
                kernel.cz(q[q_indices[0]], q[q_indices[1]])
            elif name == "swap":
                kernel.swap(q[q_indices[0]], q[q_indices[1]])

    # Measure full register in allocation order (q[0]..q[n-1]); remapped on host
    kernel.mz(q)

    eval_angles_fn = _compile_angle_evaluator(angle_exprs, orig_params)
    return kernel, eval_angles_fn


def _get_cudaq_executor(full_circuit, noise_model, coupling_map):
    cache_key = (id(full_circuit), id(noise_model), id(coupling_map))
    if cache_key in _CUDAQ_CACHE:
        return _CUDAQ_CACHE[cache_key]

    use_gpu_trajectories = (noise_model is None) or (full_circuit.num_qubits > 8)
    if use_gpu_trajectories:
        cudaq.set_target("nvidia", option="mqpu")
    else:
        cudaq.set_target("density-matrix-cpu")

    effective_cm = None
    if coupling_map is not None:
        cm = (
            CouplingMap(coupling_map)
            if not isinstance(coupling_map, CouplingMap)
            else coupling_map
        )
        active_qubits = list(range(full_circuit.num_qubits))
        if cm.size() > full_circuit.num_qubits:
            reduced = cm.reduce(active_qubits)
            effective_cm = reduced if reduced.is_connected() else None
        else:
            effective_cm = cm

    nm_basis = (
        getattr(noise_model, "basis_gates", None)
        if noise_model is not None
        else None
    )
    if nm_basis:
        overlap = [g for g in nm_basis if g in _SUPPORTED_GATES]
        has_2q = any(g in ("cx", "cz", "swap") for g in overlap)
        allowed_basis = (
            overlap + [g for g in ("rx", "ry", "rz") if g not in overlap]
            if has_2q
            else list(_SUPPORTED_GATES)
        )
    else:
        allowed_basis = list(_SUPPORTED_GATES)

    transpiled_qc = transpile(
        full_circuit,
        coupling_map=effective_cm,
        basis_gates=allowed_basis,
        optimization_level=1,
    )

    meas_map = {}
    for inst in transpiled_qc.data:
        if inst.operation.name == "measure":
            q_idx = transpiled_qc.find_bit(inst.qubits[0]).index
            c_idx = transpiled_qc.find_bit(inst.clbits[0]).index
            meas_map[c_idx] = q_idx

    clean_qc = transpiled_qc.remove_final_measurements(inplace=False)
    n_clbits = len(meas_map)
    meas_wires = [meas_map[c] for c in range(n_clbits - 1, -1, -1)]

    kernel, eval_angles_fn = _build_cudaq_kernel(
        clean_qc, list(full_circuit.parameters)
    )
    cq_noise = _convert_qiskit_noise_to_cudaq(noise_model)

    readout_matrices = {}
    if noise_model is not None:
        default_ro = getattr(noise_model, "_default_readout_error", None)
        local_ro = getattr(noise_model, "_local_readout_errors", {})
        for bit_pos, phys_q in enumerate(meas_wires):
            ro = local_ro.get((phys_q,), default_ro)
            if ro is not None:
                readout_matrices[bit_pos] = np.asarray(
                    ro.probabilities, dtype=np.float64
                )

    bitstrings = [format(i, f"0{n_clbits}b") for i in range(2**n_clbits)]
    bit_weights = 1 << np.arange(n_clbits - 1, -1, -1, dtype=np.int64)

    _CUDAQ_CACHE[cache_key] = (
        kernel,
        eval_angles_fn,
        cq_noise,
        readout_matrices,
        meas_wires,
        n_clbits,
        bitstrings,
        bit_weights,
        use_gpu_trajectories,
    )
    return _CUDAQ_CACHE[cache_key]


def cudaq_multi_job(param_sets, full_circuit, backend_obj, shots=1024, seed=None):
    (
        kernel,
        eval_angles_fn,
        cq_noise,
        readout_matrices,
        meas_wires,
        n_clbits,
        bitstrings,
        bit_weights,
        use_gpu_trajectories,
    ) = _get_cudaq_executor(
        full_circuit,
        backend_obj["noise_model"],
        backend_obj["coupling_map"],
    )

    angle_batch = eval_angles_fn(np.asarray(param_sets, dtype=np.float64))

    if use_gpu_trajectories:
        num_qpus = max(1, cudaq.get_target().num_qpus())
        futures = [
            cudaq.sample_async(
                kernel,
                row.tolist(),
                shots_count=shots,
                explicit_measurements=False,
                noise_model=cq_noise,
                qpu_id=idx % num_qpus,
            )
            for idx, row in enumerate(angle_batch)
        ]
        sample_results = [fut.get() for fut in futures]
    else:
        sample_results = [
            cudaq.sample(
                kernel,
                row.tolist(),
                shots_count=shots,
                noise_model=cq_noise,
            )
            for row in angle_batch
        ]

    rng = np.random.default_rng(seed)
    counts_list = []
    for sample_res in sample_results:
        # Remap CUDA-Q allocation order (q[0]..q[n-1]) to Qiskit MSB..LSB order
        raw_counts = {}
        for bs, count in sample_res.items():
            remapped = "".join(bs[w] for w in meas_wires)
            raw_counts[remapped] = raw_counts.get(remapped, 0) + int(count)

        if readout_matrices:
            totals = np.zeros(1 << n_clbits, dtype=np.int64)
            for bs, count in raw_counts.items():
                bits = np.fromiter((int(b) for b in bs), dtype=np.int64, count=n_clbits)
                p_flips = np.array(
                    [
                        readout_matrices[pos][bits[pos], 1 - bits[pos]]
                        if pos in readout_matrices
                        else 0.0
                        for pos in range(n_clbits)
                    ],
                    dtype=np.float64,
                )
                flipped = bits ^ (rng.random((count, n_clbits)) < p_flips)
                totals += np.bincount(flipped @ bit_weights, minlength=1 << n_clbits)
            counts_list.append(
                {bitstrings[i]: int(c) for i, c in enumerate(totals) if c > 0}
            )
        else:
            counts_list.append(raw_counts)

    return counts_list