import jax
import jax.numpy as jnp
import numpy as np
import pennylane as qml
from qiskit import transpile
from qiskit.circuit import Parameter, ParameterVector
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap

jax.config.update("jax_enable_x64", True)

_PL_CACHE = {}


def _sanitize_and_spec_parameters(qc, orig_params):
    """Rename invalid Python identifiers (like '$\\theta$') and map each parameter
    to its exact index in list(full_circuit.parameters)."""
    orig_index = {p: idx for idx, p in enumerate(orig_params)}

    seen = []
    seen_ids = set()
    used_names = set()
    rename_map = {}

    for inst in qc.data:
        for param_expr in inst.operation.params:
            if not hasattr(param_expr, "parameters"):
                continue
            sub_params = sorted(
                param_expr.parameters,
                key=lambda p: (
                    (p.vector.name, p.index) if hasattr(p, "vector") else (p.name, 0)
                ),
            )
            for sp in sub_params:
                if hasattr(sp, "vector"):
                    key = id(sp.vector)
                    if key in seen_ids:
                        continue
                    seen_ids.add(key)

                    orig_name = sp.vector.name
                    cleaned = "".join(
                        ch for ch in orig_name if ch.isalnum() or ch == "_"
                    )
                    if not cleaned or not cleaned.isidentifier():
                        cleaned = f"vec_{len(used_names)}"
                    safe_name = cleaned
                    while safe_name in used_names:
                        safe_name = f"{cleaned}_{len(used_names)}"
                    used_names.add(safe_name)

                    if safe_name != orig_name:
                        new_vec = ParameterVector(safe_name, len(sp.vector))
                        for old_el, new_el in zip(sp.vector, new_vec):
                            rename_map[old_el] = new_el

                    idx_arr = np.array(
                        [orig_index[el] for el in sp.vector], dtype=np.int32
                    )
                    seen.append((safe_name, idx_arr, True))
                else:
                    key = id(sp)
                    if key in seen_ids:
                        continue
                    seen_ids.add(key)

                    orig_name = sp.name
                    cleaned = "".join(
                        ch for ch in orig_name if ch.isalnum() or ch == "_"
                    )
                    if not cleaned or not cleaned.isidentifier():
                        cleaned = f"param_{len(used_names)}"
                    safe_name = cleaned
                    while safe_name in used_names:
                        safe_name = f"{cleaned}_{len(used_names)}"
                    used_names.add(safe_name)

                    if safe_name != orig_name:
                        rename_map[sp] = Parameter(safe_name)

                    idx_arr = np.array([orig_index[sp]], dtype=np.int32)
                    seen.append((safe_name, idx_arr, False))

    sanitized_qc = (
        qc.assign_parameters(rename_map, inplace=False) if rename_map else qc
    )
    return sanitized_qc, seen


def _get_pl_noisy_executor(full_circuit, noise_model, coupling_map):
    cache_key = (id(full_circuit), id(noise_model), id(coupling_map))
    if cache_key in _PL_CACHE:
        return _PL_CACHE[cache_key]

    orig_params = list(full_circuit.parameters)

    # 1. Normalize and reduce coupling_map to active circuit qubits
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

    basis_gates = (
        getattr(noise_model, "basis_gates", None)
        if noise_model is not None
        else None
    )
    transpiled_qc = transpile(
        full_circuit,
        coupling_map=effective_cm,
        basis_gates=basis_gates,
        optimization_level=1,
    )

    # 2. Record classical bit -> physical qubit mapping before removing measurements
    meas_map = {}
    for inst in transpiled_qc.data:
        if inst.operation.name == "measure":
            q_idx = transpiled_qc.find_bit(inst.qubits[0]).index
            c_idx = transpiled_qc.find_bit(inst.clbits[0]).index
            meas_map[c_idx] = q_idx

    clean_qc = transpiled_qc.remove_final_measurements(inplace=False)
    sanitized_qc, param_specs = _sanitize_and_spec_parameters(clean_qc, orig_params)

    n_qubits = sanitized_qc.num_qubits
    n_clbits = len(meas_map)
    meas_wires = [meas_map[c] for c in range(n_clbits - 1, -1, -1)]

    # 3. Extract readout error matrices from Qiskit's NoiseModel
    readout_matrices = {}
    if noise_model is not None:
        default_ro = getattr(noise_model, "_default_readout_error", None)
        local_ro = getattr(noise_model, "_local_readout_errors", {})
        for phys_q in meas_wires:
            ro = local_ro.get((phys_q,), default_ro)
            if ro is not None:
                readout_matrices[phys_q] = jnp.asarray(
                    ro.probabilities, dtype=jnp.float64
                )

    # 4. Build PennyLane mixed-state simulator on JAX GPU
    pl_qfunc = qml.from_qiskit(sanitized_qc)
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev, interface="jax")
    def base_qnode(p_vec):
        param_kwargs = {
            name: (p_vec[idx_arr] if is_vector else p_vec[int(idx_arr[0])])
            for name, idx_arr, is_vector in param_specs
        }
        pl_qfunc(**param_kwargs)
        return qml.probs(wires=meas_wires)

    # One-time verification that parameter binding & bitstring order match Qiskit
    test_vec = np.linspace(0.15, 1.35, len(orig_params), dtype=np.float64)
    bound_test = clean_qc.assign_parameters(
        {p: float(v) for p, v in zip(orig_params, test_vec)}, inplace=False
    )
    sv_probs = Statevector.from_instruction(bound_test).probabilities(
        qargs=meas_wires[::-1]
    )
    pl_test_probs = np.asarray(
        jax.jit(base_qnode)(jnp.asarray(test_vec, dtype=jnp.float64))
    )
    if not np.allclose(sv_probs, pl_test_probs, atol=1e-5):
        raise RuntimeError(
            f"Qiskit vs PennyLane probability mismatch: "
            f"max diff = {np.max(np.abs(sv_probs - pl_test_probs)):.3e}"
        )
    if not np.allclose(sv_probs, pl_test_probs, atol=1e-5):
        raise RuntimeError(
            f"Qiskit vs PennyLane probability mismatch: "
            f"max diff = {np.max(np.abs(sv_probs - pl_test_probs)):.3e}"
        )

    qnode = (
        qml.add_noise(base_qnode, qml.from_qiskit_noise(noise_model))
        if noise_model is not None
        else base_qnode
    )

    # 5. Vectorize across all parameter sets and compile for single or multi-GPU
    def batched_noisy_probs(param_batch):
        probs = jax.vmap(qnode)(param_batch)
        if readout_matrices:
            probs_tensor = probs.reshape((-1,) + (2,) * n_clbits)
            for axis_offset, phys_q in enumerate(meas_wires):
                if phys_q in readout_matrices:
                    axis = axis_offset + 1
                    probs_tensor = jnp.tensordot(
                        probs_tensor, readout_matrices[phys_q], axes=([axis], [0])
                    )
                    probs_tensor = jnp.moveaxis(probs_tensor, -1, axis)
            probs = probs_tensor.reshape((-1, 2**n_clbits))
        return probs

    jit_probs_fn = jax.jit(batched_noisy_probs)
    gpu_devices = [d for d in jax.local_devices() if d.platform == "gpu"]
    pmap_probs_fn = (
        jax.pmap(batched_noisy_probs, devices=gpu_devices)
        if len(gpu_devices) > 1
        else None
    )
    bitstrings = [format(i, f"0{n_clbits}b") for i in range(2**n_clbits)]

    _PL_CACHE[cache_key] = (jit_probs_fn, pmap_probs_fn, len(gpu_devices), bitstrings)
    return _PL_CACHE[cache_key]


def pennylane_multi_job(param_sets, full_circuit, backend_obj, shots=1024, seed=None):
    jit_probs_fn, pmap_probs_fn, n_gpus, bitstrings = _get_pl_noisy_executor(
        full_circuit,
        backend_obj["noise_model"],
        backend_obj["coupling_map"],
    )

    params_arr = jnp.asarray(param_sets, dtype=jnp.float64)

    if pmap_probs_fn is not None and len(params_arr) >= n_gpus:
        n = len(params_arr)
        pad = (-n) % n_gpus
        if pad:
            params_arr = jnp.pad(params_arr, ((0, pad), (0, 0)))
        sharded = params_arr.reshape((n_gpus, -1, params_arr.shape[-1]))
        probs_batch = np.asarray(
            pmap_probs_fn(sharded).reshape((-1, len(bitstrings)))[:n]
        )
    else:
        probs_batch = np.asarray(jit_probs_fn(params_arr))

    probs_batch = np.clip(probs_batch, 0.0, 1.0)
    probs_batch /= probs_batch.sum(axis=1, keepdims=True)

    rng = np.random.default_rng(seed)
    counts_list = []
    for probs in probs_batch:
        sampled = rng.multinomial(shots, probs)
        counts_list.append(
            {bitstrings[i]: int(c) for i, c in enumerate(sampled) if c > 0}
        )
    return counts_list