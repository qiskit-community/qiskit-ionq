# This code is part of Qiskit.
#
# (C) Copyright IBM 2017, 2018.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# Copyright 2021 IonQ, Inc. (www.ionq.com)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native gateset for IonQ hardware."""

import math
import warnings

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.gate import Gate
from qiskit.circuit.parameterexpression import ParameterValueType


class GPIGate(Gate):
    r"""Single-qubit GPI gate.
    **Circuit symbol:**
    .. parsed-literal::
             ┌───────┐
        q_0: ┤ GPI(φ)├
             └───────┘
    **Matrix Representation:**

    .. math::

       GPI(\phi) =
            \begin{pmatrix}
                0 & e^{-i*2*\pi*\phi} \\
                e^{i*2*\pi*\phi} & 0
            \end{pmatrix}
    """

    def __init__(self, phi: ParameterValueType, label: str | None = None):
        """Create new GPI gate."""
        super().__init__("gpi", 1, [phi], label=label)

    def _define(self):
        """Define the GPI gate in terms of standard gates for QASM export."""
        qc = QuantumCircuit(1, name=self.name)
        phi = self.params[0]
        qc.u(math.pi, 2 * math.pi * phi, math.pi - 2 * math.pi * phi, 0)
        self.definition = qc

    def __array__(self, dtype=None, copy=None):
        """Return a numpy array for the GPI gate."""
        top = np.exp(-1j * 2 * math.pi * self.params[0])
        bottom = np.exp(1j * 2 * math.pi * self.params[0])
        arr = np.array([[0, top], [bottom, 0]])  # build without dtype first
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)  # avoid unnecessary copy
        if copy is True:
            return arr.copy()
        return arr


class GPI2Gate(Gate):
    r"""Single-qubit GPI2 gate.
    **Circuit symbol:**
    .. parsed-literal::
             ┌───────┐
        q_0: ┤GPI2(φ)├
             └───────┘
    **Matrix Representation:**

    .. math::

        GPI2(\phi) =
            \frac{1}{\sqrt{2}}
            \begin{pmatrix}
                1 & -i*e^{-i*2*\pi*\phi} \\
                -i*e^{i*2*\pi*\phi} & 1
            \end{pmatrix}
    """

    def __init__(self, phi: ParameterValueType, label: str | None = None):
        """Create new GPI2 gate."""
        super().__init__("gpi2", 1, [phi], label=label)

    def _define(self):
        """Define the GPI2 gate in terms of standard gates for QASM export."""
        qc = QuantumCircuit(1, name=self.name)
        phi = self.params[0]
        qc.u(
            math.pi / 2,
            2 * math.pi * phi - math.pi / 2,
            math.pi / 2 - 2 * math.pi * phi,
            0,
        )
        self.definition = qc

    def __array__(self, dtype=None, copy=None):
        """Return a numpy array for the GPI2 gate."""
        top = -1j * np.exp(-1j * self.params[0] * 2 * math.pi)
        bottom = -1j * np.exp(1j * self.params[0] * 2 * math.pi)
        arr = (1 / np.sqrt(2)) * np.array([[1, top], [bottom, 1]])
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy is True:
            return arr.copy()
        return arr


class MSGate(Gate):
    r"""Entangling 2-Qubit MS gate.

    .. deprecated:: 1.3.0
        The systems that ran MS natively are retired. Use :class:`ZZGate` instead.

    **Circuit symbol:**
    .. parsed-literal::
              _______
        q_0: ┤       ├-
             |MS(ϴ,0)|
        q_1: ┤       ├-
             └───────┘
    **Matrix representation:**

    .. math::

       MS(\phi_0, \phi_1, \theta) =
            \begin{pmatrix}
                cos(\theta*\pi) & 0 & 0 & -i*e^{-i*2*\pi(\phi_0+\phi_1)}*sin(\theta*\pi) \\
                0 & cos(\theta*\pi) & -i*e^{i*2*\pi(\phi_0-\phi_1)}*sin(\theta*\pi) & 0 \\
                0 & -i*e^{-i*2*\pi(\phi_0-\phi_1)}*sin(\theta*\pi) & cos(\theta*\pi) & 0 \\
                -i*e^{i*2*\pi(\phi_0+\phi_1)}*sin(\theta*\pi) & 0 & 0 & cos(\theta*\pi)
            \end{pmatrix}
    """

    def __init__(
        self,
        phi0: ParameterValueType,
        phi1: ParameterValueType,
        theta: ParameterValueType = 0.25,
        label: str | None = None,
    ):
        """Create new MS gate."""
        warnings.warn(
            "MSGate is deprecated and will be removed in a future release. "
            "Use ZZGate instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            "ms",
            2,
            [phi0, phi1, theta],
            label=label,
        )

    def _define(self):
        """Define the MS gate in terms of standard gates for QASM export."""
        qc = QuantumCircuit(2, name=self.name)
        phi0, phi1, theta = self.params
        qc.rz(-2 * math.pi * phi0, 0)
        qc.rz(-2 * math.pi * phi1, 1)
        qc.rxx(2 * math.pi * theta, 0, 1)
        qc.rz(2 * math.pi * phi0, 0)
        qc.rz(2 * math.pi * phi1, 1)
        self.definition = qc

    def __array__(self, dtype=None, copy=None):
        """Return a numpy array for the MS gate."""
        phi0, phi1, theta = self.params
        diag = np.cos(math.pi * theta)
        sin = np.sin(math.pi * theta)
        arr = np.array(
            [
                [diag, 0, 0, sin * -1j * np.exp(-1j * 2 * math.pi * (phi0 + phi1))],
                [0, diag, sin * -1j * np.exp(1j * 2 * math.pi * (phi0 - phi1)), 0],
                [0, sin * -1j * np.exp(-1j * 2 * math.pi * (phi0 - phi1)), diag, 0],
                [sin * -1j * np.exp(1j * 2 * math.pi * (phi0 + phi1)), 0, 0, diag],
            ]
        )
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy is True:
            return arr.copy()
        return arr


def _ms_gate(
    phi0: ParameterValueType,
    phi1: ParameterValueType,
    theta: ParameterValueType = 0.25,
) -> MSGate:
    """Build an MSGate for internal use, without the deprecation warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="MSGate is deprecated", category=DeprecationWarning
        )
        return MSGate(phi0, phi1, theta)


class ZZGate(Gate):
    r"""Two-qubit ZZ-rotation gate.
    **Circuit Symbol:**
    .. parsed-literal::
        q_0: ───■────
                │zz(θ)
        q_1: ───■────
    **Matrix Representation:**

    .. math::

        ZZ(\theta) =
            \begin{pmatrix}
                e^{-i \theta*\pi} & 0 & 0 & 0 \\
                0 & e^{i \theta*\pi} & 0 & 0 \\
                0 & 0 & e^{i \theta*\pi} & 0 \\
                0 & 0 & 0 & e^{-i \theta\*\pi}
            \end{pmatrix}
    """

    def __init__(self, theta: ParameterValueType, label: str | None = None):
        """Create new ZZ gate."""
        super().__init__("zz", 2, [theta], label=label)

    def _define(self):
        """Define the ZZ gate in terms of standard gates for QASM export."""
        qc = QuantumCircuit(2, name=self.name)
        theta = self.params[0]
        qc.rzz(2 * math.pi * theta, 0, 1)
        self.definition = qc

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """Return a numpy array for the ZZ gate."""
        itheta2 = 1j * float(self.params[0]) * math.pi
        arr = np.array(
            [
                [np.exp(-itheta2), 0, 0, 0],
                [0, np.exp(itheta2), 0, 0],
                [0, 0, np.exp(itheta2), 0],
                [0, 0, 0, np.exp(-itheta2)],
            ]
        )
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy is True:
            return arr.copy()
        return arr
