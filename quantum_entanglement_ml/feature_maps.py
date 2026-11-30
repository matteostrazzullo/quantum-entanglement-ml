"""Two 2-qubit feature maps that differ only by the ZZ entangling block.

Per repetition:
    H on both qubits
    P(2 x_i) on qubit i                                         (data encoding)
    [entangling only]  CX(0,1) . P(2 * lam * (pi-x0)(pi-x1))_1 . CX(0,1)   (ZZ phase)

`lam` (zz_strength) scales the interaction. lam = 1 is Qiskit's
`zz_feature_map(2, reps)` with linear entanglement (checked in the tests);
lam = 0 gives a circuit whose CX gates cancel, i.e. the non-entangling map.
The non-entangling map is a product circuit U_0(x0) (x) U_1(x1).
"""
from __future__ import annotations

import numpy as np
from qiskit.circuit import ParameterVector, QuantumCircuit

N_QUBITS = 2


def build_feature_map(entangling: bool, reps: int = 2, zz_strength: float = 1.0) -> QuantumCircuit:
    x = ParameterVector("x", N_QUBITS)
    if entangling:
        name = "ZZ-FM" if zz_strength == 1.0 else f"ZZ-FM(lam={zz_strength:g})"
    else:
        name ="Z-FM"
    qc = QuantumCircuit(N_QUBITS, name=name)
    for _ in range(reps):
        qc.h([0, 1])  # equal superposition, so the phases below become observable
        for i in range(N_QUBITS):
            qc.p(2.0 *x[i], i)  # feature x_i is encoded as a phase on qubit i
        if entangling:
            qc.cx(0, 1)  # CX-P-CX adds a phase only when the two qubits differ
            qc.p(2.0 * zz_strength * (np.pi - x[0]) * (np.pi -x[1]),1)  # phase depends on x0*x1 jointly
            qc.cx(0, 1)
    return qc
