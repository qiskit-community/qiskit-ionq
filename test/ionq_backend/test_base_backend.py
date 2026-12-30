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

# Copyright 2020 IonQ, Inc. (www.ionq.com)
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

"""Tests for the IonQ's Backend base/super-class."""

# pylint: disable=redefined-outer-name

import warnings
from unittest import mock
from collections import Counter

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap

from qiskit_ionq import (
    MSGate,
    TrappedIonOptimizerPlugin,
    ZZGate,
    add_equivalences,
    exceptions,
    ionq_backend,
    ionq_client,
    ionq_job,
)
from qiskit_ionq.helpers import get_user_agent

from .. import conftest

# Real _fetch_connectivity captured before the autouse fixture stubs it.
_REAL_FETCH_CONNECTIVITY = ionq_backend.IonQBackend._fetch_connectivity


def test_simulator_status_is_true(mock_backend):
    """Simulator ``status()`` returns ``True`` (short-circuits before HTTP)."""
    assert mock_backend.status() is True


def test_qpu_status_with_real_cal(qpu_backend, requests_mock):
    """Real-QPU ``Characterization`` payloads omit ``status`` per the v0.4
    spec, so ``Characterization.status`` must fall back, not ``KeyError``.
    """
    client = qpu_backend.client
    url = client.make_path(
        "backends", qpu_backend._api_backend_name, "characterizations"
    )
    requests_mock.get(
        url,
        json={
            "characterizations": [
                {
                    "id": "abc-123",
                    "backend": qpu_backend._api_backend_name,
                    "date": "2026-01-01T00:00:00Z",
                    "qubits": 25,
                    "connectivity": [[0, 1], [0, 2]],
                    "fidelity": {"spam": {"median": 0.99}},
                    "timing": {},
                }
            ],
            "pages": 0,
        },
    )
    assert qpu_backend.status() is True


def test_get_cal_data_no_chars(qpu_backend, requests_mock):
    """``{"characterizations": null}`` (seen on backends without data like
    ``qpu.qpu``) must yield ``[]``, not ``TypeError``. The convenience
    wrapper returns ``None`` in the same situation. Backend.status() must
    surface that as ``False``, not crash.
    """
    client = qpu_backend.client
    name = qpu_backend._api_backend_name
    url = client.make_path("backends", name, "characterizations")
    requests_mock.get(url, json={"characterizations": None, "pages": 0})
    assert client.get_calibration_data(name, limit=1) == []
    assert client.get_latest_calibration(name) is None
    assert qpu_backend.status() is False


def test_get_cal_data_always_list(qpu_backend, requests_mock):
    """``get_calibration_data`` returns a list regardless of ``limit``;
    ``get_latest_calibration`` is the way to ask for a single entry.
    """
    client = qpu_backend.client
    name = qpu_backend._api_backend_name
    url = client.make_path("backends", name, "characterizations")

    def _cal(uid):
        return {
            "id": uid,
            "backend": name,
            "date": "2026-01-01T00:00:00Z",
            "qubits": 25,
            "connectivity": [[0, 1]],
            "fidelity": {},
            "timing": {},
        }

    requests_mock.get(
        url,
        json={"characterizations": [_cal("a"), _cal("b")], "pages": 1},
    )
    chars = client.get_calibration_data(name, limit=2)
    assert isinstance(chars, list) and len(chars) == 2
    latest = client.get_latest_calibration(name)
    assert latest is not None and latest.id == "a"


def test_client_property(mock_backend):
    """
    Test that the client property is an IonQClient instance.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
    """
    # Client will be lazily created.
    client = mock_backend.client
    assert isinstance(client, ionq_client.IonQClient)


def test_retrieve_job(mock_backend, requests_mock):
    """
    Test that retrieve job returns a valid job instance.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """
    path = mock_backend.client.make_path("jobs", "fake_job_id")
    requests_mock.get(path, json=conftest.dummy_job_response("fake_job_id"))
    job = mock_backend.retrieve_job("fake_job_id")
    assert isinstance(job, ionq_job.IonQJob)
    assert job.job_id() == "fake_job_id"


def test_retrieve_jobs(mock_backend, requests_mock):
    """
    Test that retrieve job returns a valid job instance.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """
    job_ids = [f"fake_job_{i}" for i in range(10)]
    for job_id in job_ids:
        path = mock_backend.client.make_path("jobs", job_id)
        requests_mock.get(path, json=conftest.dummy_job_response(job_id))
    jobs = mock_backend.retrieve_jobs(job_ids)

    # They're all jobs.
    assert all(isinstance(job, ionq_job.IonQJob) for job in jobs)

    # All IDs are accounted for
    assert sorted(job_ids) == sorted([job.job_id() for job in jobs])


@pytest.mark.parametrize(
    "creds,msg",
    [
        ({}, "Credentials `token` not present in provider."),
        ({"token": None}, "Credentials `token` may not be None!"),
        ({"token": "something"}, "Credentials `url` not present in provider."),
        (
            {"token": "something", "url": None},
            "Credentials `url` may not be None!",
        ),
    ],
)
def test_create_client_exceptions(mock_backend, creds, msg):
    """Test various exceptions that can be raised during client creation.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        creds (dict): A dictionary of bad credentials values.
        msg (str): An expected error for `creds`.
    """
    fake_provider = mock.MagicMock()
    fake_provider.credentials = creds
    provider_patch = mock.patch.object(mock_backend, "_provider", fake_provider)
    with provider_patch, pytest.raises(exceptions.IonQCredentialsError) as exc_info:
        mock_backend._create_client()

    assert str(exc_info.value.message) == msg


def test_run(mock_backend, requests_mock):
    """Test that the backend `run` submits a circuit and returns its job.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """
    path = mock_backend.client.make_path("jobs")
    dummy_response = conftest.dummy_job_response("fake_job")

    # Mock the call to submit:
    requests_mock.post(path, json=dummy_response, status_code=200)

    # Run a dummy circuit.
    qc = QuantumCircuit(1)
    qc.measure_all()
    job = mock_backend.run(qc)

    assert isinstance(job, ionq_job.IonQJob)
    assert job.job_id() == "fake_job"


def test_run_single_element_list(mock_backend, requests_mock):
    """Test that the backend `run` submits a circuit in a single-element list.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """
    path = mock_backend.client.make_path("jobs")
    dummy_response = conftest.dummy_job_response("fake_job")

    # Mock the call to submit:
    requests_mock.post(path, json=dummy_response, status_code=200)

    # Run a dummy circuit.
    qc = QuantumCircuit(1)
    qc.measure_all()
    job = mock_backend.run([qc])

    assert isinstance(job, ionq_job.IonQJob)
    assert job.job_id() == "fake_job"


class MockBackendWithQubitCapacity(ionq_backend.IonQBackend):
    """A mock backend for testing super-class behavior in isolation."""

    def __init__(self, provider, num_qubits, *, name: str = "ionq_mock_backend"):
        """
        Build a minimal mock backend that satisfies BackendV2.
        """
        super().__init__(
            provider=provider,
            name=name,
            description="IonQ Mock Backend",
            gateset="qis",
            num_qubits=num_qubits,
            simulator=True,
            max_shots=10_000,
        )


def test_run_catalog_capacity_overrides_backend_qubits(
    provider, requests_mock, monkeypatch
):
    """Test that the API catalog's backend qubit capacity is the source of
    truth: it takes precedence over a larger, explicit backend qubit number."""
    qc = QuantumCircuit(5, name="too_wide")
    qc.measure_all()

    backend_qubits = 11
    server_qubits_into_catalog = 4
    mock_backend = MockBackendWithQubitCapacity(provider, num_qubits=backend_qubits)
    config = {
        "qubits": server_qubits_into_catalog,
        "supported_gates": ["x", "y", "z", "h", "rx", "ry", "rz", "cnot", "swap"],
        "supported_native_gates": ["gpi", "gpi2"],
        "supported_error_mitigations": ["Debias", "Sharpen"],
    }
    monkeypatch.setattr(
        type(mock_backend._provider),
        "get_backend_config",
        lambda self, name: config,
    )
    with pytest.raises(
        exceptions.IonQBackendError,
        match=r"'too_wide' uses 5 qubits.*supports at most 4 qubits",
    ):
        mock_backend.run(qc)

    # The circuit was rejected client-side, before any API call.
    assert len(requests_mock.request_history) == 0


def test_user_num_qubits_not_backend_qubit_capacity(
    provider, requests_mock, monkeypatch
):
    """Test that a user-defined ``num_qubits`` is never treated as the backend
    qubit capacity: without a catalog entry, even a circuit wider than the
    backend qubit count is submitted and the decision is left to the server
    (which may well support it)."""
    config_with_no_catalog = {}

    backend_qubits = 11
    circuit_qubits = 12
    mock_backend = MockBackendWithQubitCapacity(provider, num_qubits=backend_qubits)
    monkeypatch.setattr(
        type(mock_backend._provider),
        "get_backend_config",
        lambda self, name: config_with_no_catalog,
    )
    path = mock_backend.client.make_path("jobs")
    requests_mock.post(
        path, json=conftest.dummy_job_response("fake_job"), status_code=200
    )

    qc = QuantumCircuit(circuit_qubits)
    qc.measure_all()
    job = mock_backend.run(qc)

    assert job.job_id() == "fake_job"


def test_run_rejects_too_many_qubits_in_list(provider, requests_mock, monkeypatch):
    """Test that the backend-qubit-capacity check covers every circuit in a
    list."""

    num_qubits_okay = 2
    num_qubits_too_wide = 5
    server_qubits_into_catalog = 4
    good_circuit = QuantumCircuit(num_qubits_okay)
    good_circuit.measure_all()
    too_wide = QuantumCircuit(num_qubits_too_wide, name="too_wide")
    too_wide.measure_all()

    mock_backend = MockBackendWithQubitCapacity(
        provider, num_qubits=server_qubits_into_catalog
    )
    config = {
        "qubits": server_qubits_into_catalog,
        "supported_gates": ["x", "y", "z", "h", "rx", "ry", "rz", "cnot", "swap"],
        "supported_native_gates": ["gpi", "gpi2"],
        "supported_error_mitigations": ["Debias", "Sharpen"],
    }
    monkeypatch.setattr(
        type(mock_backend._provider),
        "get_backend_config",
        lambda self, name: config,
    )
    with pytest.raises(exceptions.IonQBackendError, match="too_wide"):
        mock_backend.run([good_circuit, too_wide])

    assert len(requests_mock.request_history) == 0


def test_run_extras(mock_backend, requests_mock):
    """Test that the backend `run` accepts an arbitrary parameter dictionary.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """
    path = mock_backend.client.make_path("jobs")
    dummy_response = conftest.dummy_job_response("fake_job")

    # Mock the call to submit:
    requests_mock.post(path, json=dummy_response, status_code=200)

    # Run a dummy circuit.
    qc = QuantumCircuit(1, metadata={"experiment": "abc123"})
    qc.measure_all()
    job = mock_backend.run(
        qc,
        extra_query_params={
            "error_mitigation": {"debias": True},
        },
        extra_metadata={
            "iteration": "10",
        },
    )

    assert isinstance(job, ionq_job.IonQJob)
    assert job.job_id() == "fake_job"
    assert job.extra_query_params == {
        "error_mitigation": {"debias": True},
    }
    assert job.extra_metadata == {
        "iteration": "10",
    }
    assert job.circuit.metadata == {"experiment": "abc123"}


def test_warn_null_mappings(mock_backend, requests_mock):
    """Test that a circuit without measurements emits
    a warning.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """
    path = mock_backend.client.make_path("jobs")
    dummy_response = conftest.dummy_job_response("fake_job")

    # Mock the call to submit:
    requests_mock.post(path, json=dummy_response, status_code=200)

    # Create a circuit with no measurement gates
    qc = QuantumCircuit(1, 1)
    qc.h(0)

    with pytest.warns(UserWarning) as warninfo:
        mock_backend.run(qc)
    assert "Circuit is not measuring any qubits" in {str(w.message) for w in warninfo}


def test_multiexp_job(mock_backend, requests_mock):
    """Test that the backend `run` handles more than one circuit.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """
    path = mock_backend.client.make_path("jobs")
    dummy_response = conftest.dummy_job_response("fake_job")

    # Mock the call to submit:
    requests_mock.post(path, json=dummy_response, status_code=200)

    # Run a dummy multi-experiment job.
    qc1 = QuantumCircuit(1, 1)
    qc1.h(0)
    qc1.measure(0, 0)
    qc2 = QuantumCircuit(1, 1)
    qc2.x(0)
    qc2.measure(0, 0)
    job = mock_backend.run([qc1, qc2])

    # Verify json payload
    assert len(job.circuit) == 2
    assert len(requests_mock.request_history) == 1
    request = requests_mock.request_history[0]
    assert request.method == "POST"
    assert request.url == path
    request_json = request.json()
    assert "qiskit_header" in request_json["metadata"]
    # delete the qiskit_header field
    del request_json["metadata"]["qiskit_header"]
    assert request_json == {
        "backend": "mock_backend",
        "shots": 1024,
        "name": f"{len(job.circuit)} circuits",
        "type": "ionq.multi-circuit.v1",
        "input": {
            "gateset": "qis",
            "qubits": 1,
            "circuits": [
                {
                    "name": qc1.name,
                    "circuit": [{"gate": "h", "targets": [0]}],
                },
                {
                    "name": qc2.name,
                    "circuit": [{"gate": "x", "targets": [0]}],
                },
            ],
        },
        "metadata": {
            "shots": "1024",
            "sampler_seed": "None",
            "user_agent": get_user_agent(),
        },
    }


def test_backend_memory(mock_backend, requests_mock):
    """Test that memory is handled correctly.

    Args:
        mock_backend (MockBackend): A fake/mock IonQBackend.
        requests_mock (:class:`request_mock.Mocker`): A requests mocker.
    """

    job_id = "mem_job"
    probabilities = {"0": 0.4, "1": 0.1, "2": 0.1, "3": 0.4}
    client = mock_backend.client
    resp = conftest.dummy_job_response(job_id)

    requests_mock.get(client.make_path("jobs", job_id), status_code=200, json=resp)
    requests_mock.get(
        client.make_path("jobs", job_id, "results", "probabilities"),
        status_code=200,
        json=probabilities,
    )
    requests_mock.get(
        client.make_path("jobs", job_id, "results", "shots"),
        status_code=200,
        # The IonQ /results/shots endpoint returns a list of decimal-encoded
        # outcome integers (same convention as histogram keys), NOT preformatted
        # bitstrings. e.g. "3" means binary 11 on 2 qubits.
        json=["0", "0", "0", "0", "1", "2", "3", "3", "3", "3"],
    )

    job = ionq_job.IonQJob(
        mock_backend,
        job_id,
        passed_args={"memory": True, "shots": 1024, "sampler_seed": None},
    )
    memory = Counter(job.get_memory())
    assert memory == Counter({"00": 4, "11": 4, "01": 1, "10": 1})


def test_run_dry_run_sends_flag(mock_backend, requests_mock):
    """`backend.run(qc, dry_run=True)` must put `dry_run: true` at the top
    level of the request body. Compilation-as-a-service uses this to compile
    the circuit without executing it on the QPU."""
    path = mock_backend.client.make_path("jobs")
    requests_mock.post(
        path, json=conftest.dummy_job_response("fake_job"), status_code=200
    )

    qc = QuantumCircuit(1)
    qc.measure_all()
    mock_backend.run(qc, dry_run=True)

    assert len(requests_mock.request_history) == 1
    request_json = requests_mock.request_history[0].json()
    assert request_json["dry_run"] is True


def test_run_no_dry_run_omits_flag(mock_backend, requests_mock):
    """When `dry_run` is not supplied, the field must NOT be in the request
    body at all (so the API behaves identically to pre-1.x clients)."""
    path = mock_backend.client.make_path("jobs")
    requests_mock.post(
        path, json=conftest.dummy_job_response("fake_job"), status_code=200
    )

    qc = QuantumCircuit(1)
    qc.measure_all()
    mock_backend.run(qc)

    request_json = requests_mock.request_history[0].json()
    assert "dry_run" not in request_json


def test_dry_run_via_extra_params(mock_backend, requests_mock):
    """Back-compat: the pre-existing
    `extra_query_params={"dry_run": True}` workaround must keep working
    after the first-class kwarg is added."""
    path = mock_backend.client.make_path("jobs")
    requests_mock.post(
        path, json=conftest.dummy_job_response("fake_job"), status_code=200
    )

    qc = QuantumCircuit(1)
    qc.measure_all()
    mock_backend.run(qc, extra_query_params={"dry_run": True})

    request_json = requests_mock.request_history[0].json()
    assert request_json["dry_run"] is True


def test_native_sim_target_noise(provider):
    """Simulator native target picks its 2q gate from the noise model's config.

    Args:
        provider (IonQProvider): A test IonQProvider.
    """
    sim_backend = provider.get_backend("ionq_simulator", gateset="native")

    # Default (ideal) has no real device -> zz default.
    target_ops = [op.name for op in sim_backend.target.operations]
    assert "zz" in target_ops
    assert "ms" not in target_ops

    sim_backend.set_options(noise_model="forte-1")
    target_ops = [op.name for op in sim_backend.target.operations]
    assert "zz" in target_ops
    assert "ms" not in target_ops

    sim_backend.set_options(noise_model="aria-1")
    target_ops = [op.name for op in sim_backend.target.operations]
    assert "ms" in target_ops
    assert "zz" not in target_ops

    sim_backend.set_options(noise_model="tempo-1")
    target_ops = [op.name for op in sim_backend.target.operations]
    assert "zz" in target_ops
    assert "ms" not in target_ops


def test_forte_rzz_transpiles_to_zz(provider):
    """Test that rzz gates transpile to zz (not ms) with Forte noise model.

    Regression test for issue #210.

    Args:
        provider (IonQProvider): A test IonQProvider.
    """
    native_simulator = provider.get_backend("ionq_simulator", gateset="native")
    native_simulator.set_options(noise_model="forte-1")

    qc = QuantumCircuit(2)
    qc.rzz(1, 0, 1)

    transpiled_qc = transpile(qc, backend=native_simulator, optimization_level=3)
    ops = transpiled_qc.count_ops()

    assert "zz" in ops
    assert "ms" not in ops


@pytest.mark.parametrize("noise_model", ["ideal", "forte-1"])
@pytest.mark.parametrize("theta", [0.25, 0.1, -0.1])
def test_native_zz_survives_transpile(provider, noise_model, theta):
    """ZZGate and RZZGate each become exactly one zz on ZZ targets."""
    backend = provider.get_backend("ionq_simulator", gateset="native")
    backend.set_options(noise_model=noise_model)

    native = QuantumCircuit(backend.num_qubits)
    native.append(ZZGate(theta), [0, 1])
    standard = QuantumCircuit(backend.num_qubits)
    standard.rzz(2 * np.pi * theta, 0, 1)

    for circuit in (native, standard):
        transpiled = transpile(circuit, backend=backend, optimization_level=1)
        assert dict(transpiled.count_ops()) == {"zz": 1}
        assert Operator.from_circuit(transpiled).equiv(Operator(circuit))


@pytest.mark.parametrize("theta", [0.25, 0.1])
def test_deprecated_ms_circuit_runs_on_zz_backend(provider, theta):
    """A deprecated MSGate circuit still transpiles, to an equivalent ZZ circuit."""
    backend = provider.get_backend("ionq_simulator", gateset="native")
    circuit = QuantumCircuit(backend.num_qubits)
    with pytest.warns(DeprecationWarning, match="MSGate is deprecated"):
        circuit.append(MSGate(0.2, 0.3, theta), [0, 1])

    transpiled = transpile(circuit, backend=backend, optimization_level=1)

    ops = transpiled.count_ops()
    assert ops["zz"] == 1
    assert "ms" not in ops
    assert Operator.from_circuit(transpiled).equiv(Operator(circuit))


def test_no_ms_warning_from_internals(provider, recwarn):
    """Users who never create an MSGate never see its warning, even on Aria."""
    add_equivalences()
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    for name in ("ionq_simulator", "ionq_qpu.aria-1", "ionq_qpu.forte-1"):
        backend = provider.get_backend(name, gateset="native")
        native = transpile(circuit, backend=backend, optimization_level=1)
        TrappedIonOptimizerPlugin().pass_manager(optimization_level=1).run(native)
    assert not [w for w in recwarn if "MSGate" in str(w.message)]


@pytest.mark.parametrize(
    "name, two_q",
    [("ionq_qpu.forte-1", "zz"), ("ionq_qpu.aria-1", "ms")],
)
def test_capabilities_from_api(provider, monkeypatch, name, two_q):
    """Qubit count, native gateset, and capability lists come from the API config."""
    config = {
        "qubits": 36,
        "supported_gates": ["x", "cnot"],
        "supported_native_gates": ["gpi", "gpi2", two_q],
        "supported_error_mitigations": ["Debias", "Sharpen"],
    }
    monkeypatch.setattr(provider, "get_backend_config", lambda _name: config)

    backend = provider.get_backend(name, gateset="native")
    assert backend.num_qubits == 36
    assert backend.supported_native_gates == ["gpi", "gpi2", two_q]
    assert backend.supported_gates == ["x", "cnot"]
    assert backend.supported_error_mitigations == ["Debias", "Sharpen"]
    # native 2q gate is selected from supported_native_gates
    assert two_q in [op.name for op in backend.target.operations]

    # a populated config resolves capabilities silently
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert backend.supported_gates == ["x", "cnot"]


def test_capabilities_warn_offline(provider, monkeypatch):
    """An unavailable API config warns on capability access instead of
    silently returning an empty list."""
    monkeypatch.setattr(provider, "get_backend_config", lambda _name: {})
    backend = provider.get_backend("ionq_qpu.tempo-1")

    for prop in (
        "supported_gates",
        "supported_native_gates",
        "supported_error_mitigations",
    ):
        with pytest.warns(UserWarning, match=f"{prop} is unknown"):
            assert getattr(backend, prop) == []


@pytest.mark.parametrize("gateset", ["qis", "native"])
def test_unlisted_backend_has_no_width_limit(provider, monkeypatch, gateset):
    """An unlisted backend has unknown width, so any circuit transpiles."""
    monkeypatch.setattr(provider, "get_backend_config", lambda _name: {})
    backend = provider.get_backend("ionq_qpu.unlisted-1", gateset=gateset)
    qc = QuantumCircuit(40)
    qc.h(0)
    qc.cx(0, range(1, 40))
    assert backend.num_qubits is None
    assert transpile(qc, backend).num_qubits == 40


def test_tempo_qpu_target_zz(provider):
    """A native-gateset Tempo QPU backend exposes ZZ (not MS).

    Complements ``test_native_sim_target_noise`` (simulator noise-model path)
    by exercising the QPU path, where the 2q gate is inferred from the backend
    name rather than ``options.noise_model``.
    """
    tempo = provider.get_backend("ionq_qpu.tempo-1", gateset="native")
    target_ops = [op.name for op in tempo.target.operations]
    assert "zz" in target_ops
    assert "ms" not in target_ops
    assert {"gpi", "gpi2"}.issubset(target_ops)


def test_tempo_rzz_transpiles_to_zz(provider):
    """rzz transpiles to zz (not ms) with a Tempo noise model."""
    native_simulator = provider.get_backend("ionq_simulator", gateset="native")
    native_simulator.set_options(noise_model="tempo-1")

    qc = QuantumCircuit(2)
    qc.rzz(1, 0, 1)

    transpiled_qc = transpile(qc, backend=native_simulator, optimization_level=3)
    ops = transpiled_qc.count_ops()

    assert "zz" in ops
    assert "ms" not in ops


def test_coupling_map_restricted(provider):
    """A genuine connectivity subset becomes a restricted, symmetric Target."""
    tempo = provider.get_backend("ionq_qpu.tempo-1", gateset="native")
    tempo._num_qubits = 5
    chain = [(0, 1), (1, 2), (2, 3), (3, 4)]
    expected = {(a, b) for x, y in chain for a, b in ((x, y), (y, x))}
    with mock.patch.object(tempo, "_fetch_connectivity", return_value=chain):
        assert set(tempo.coupling_map.get_edges()) == expected
        assert tempo._restricted_coupling is True
        # the 2q gate is scoped to exactly those pairs in the Target
        assert set(tempo.target["zz"].keys()) == expected


def test_coupling_map_complete(provider):
    """A complete pair list (what Aria/Forte report) stays implicit all-to-all."""
    forte = provider.get_backend("ionq_qpu.forte-1", gateset="native")
    forte._num_qubits = 4
    complete = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    with mock.patch.object(forte, "_fetch_connectivity", return_value=complete):
        assert set(forte.coupling_map.get_edges()) == set(
            CouplingMap.from_full(4).get_edges()
        )
        assert forte._restricted_coupling is False
        # global 2q gate -> Target reports all-to-all
        assert forte.target.build_coupling_map() is None


def test_coupling_map_fallback(provider):
    """No characterization connectivity (default) -> all-to-all, unrestricted."""
    qpu = provider.get_backend("ionq_qpu.forte-1", gateset="native")
    qpu._num_qubits = 3
    # autouse fixture already stubs _fetch_connectivity -> None
    assert set(qpu.coupling_map.get_edges()) == set(
        CouplingMap.from_full(3).get_edges()
    )
    assert qpu._restricted_coupling is False


def test_sim_skips_connectivity(provider):
    """Simulators short-circuit connectivity (no network) and stay all-to-all."""
    sim = provider.get_backend("ionq_simulator")
    # Exercise the real method: it returns None for simulators before any call.
    assert _REAL_FETCH_CONNECTIVITY(sim) is None
    assert sim._restricted_coupling is False
