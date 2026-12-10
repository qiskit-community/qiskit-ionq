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

# Copyright 2024 IonQ, Inc. (www.ionq.com)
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

"""Tests for error mitigation settings serialization and the `sharpen` result kwarg."""

import json
import warnings


from qiskit import QuantumCircuit

from qiskit_ionq.helpers import qiskit_to_ionq
from qiskit_ionq import ionq_job
from ..utils import dummy_job_response


def _simple_circuit():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def _extract_em_settings(ionq_json):
    """Extract settings.error_mitigation from a serialized job payload."""
    return json.loads(ionq_json).get("settings", {}).get("error_mitigation", {})


def _setup_job(mock_backend, requests_mock, results_path_suffix=""):
    """Set up a completed mock job with an optional results URL suffix."""
    job_id = "test_id"
    client = mock_backend.client
    path = client.make_path("jobs", job_id)
    results_base = client.make_path("jobs", job_id, "results", "probabilities")
    requests_mock.get(path, status_code=200, json=dummy_job_response(job_id))
    requests_mock.get(
        results_base + results_path_suffix,
        status_code=200,
        json={"0": 0.5, "1": 0.5},
    )
    return ionq_job.IonQJob(mock_backend, job_id)


# ---------------------------------------------------------------------------
# Flat kwargs: debiasing=
# ---------------------------------------------------------------------------


def test_debiasing_true(simulator_backend):
    """debiasing=True serializes as {"debiasing": True}."""
    args = {"shots": 10, "debiasing": True}
    em_block = _extract_em_settings(
        qiskit_to_ionq(_simple_circuit(), simulator_backend, passed_args=args)
    )
    assert em_block == {"debiasing": True}


def test_debiasing_false(simulator_backend):
    """debiasing=False serializes as {"debiasing": False}."""
    args = {"shots": 10, "debiasing": False}
    em_block = _extract_em_settings(
        qiskit_to_ionq(_simple_circuit(), simulator_backend, passed_args=args)
    )
    assert em_block == {"debiasing": False}


def test_debiasing_none_produces_no_em_block(simulator_backend):
    """debiasing=None produces no error_mitigation block."""
    args = {"shots": 10, "debiasing": None}
    em_block = _extract_em_settings(
        qiskit_to_ionq(_simple_circuit(), simulator_backend, passed_args=args)
    )
    assert em_block == {}


# ---------------------------------------------------------------------------
# job_settings escape hatch
# ---------------------------------------------------------------------------


def test_flat_kwarg_merges_with_job_settings(simulator_backend):
    """Flat kwarg merges with an existing job_settings EM block.

    ``job_settings`` is a raw passthrough, so the key here stands in for any
    server-side error mitigation option without a dedicated kwarg.
    """
    args = {
        "shots": 10,
        "job_settings": {"error_mitigation": {"some_em_option": True}},
        "debiasing": False,
    }
    em_block = _extract_em_settings(
        qiskit_to_ionq(_simple_circuit(), simulator_backend, passed_args=args)
    )
    assert em_block == {"some_em_option": True, "debiasing": False}


# ---------------------------------------------------------------------------
# No EM args
# ---------------------------------------------------------------------------


def test_no_em_args_produces_no_em_block(simulator_backend):
    """No EM kwargs produces no error_mitigation block in the payload."""
    args = {"shots": 10}
    em_block = _extract_em_settings(
        qiskit_to_ionq(_simple_circuit(), simulator_backend, passed_args=args)
    )
    assert em_block == {}


# ---------------------------------------------------------------------------
# result() sharpen kwarg
# ---------------------------------------------------------------------------


def test_default_no_sharpen_param(mock_backend, requests_mock):
    """result() with no sharpen kwarg sends no sharpen query param."""
    job = _setup_job(mock_backend, requests_mock)
    assert job.result() is not None
    assert "sharpen" not in requests_mock.last_request.qs


def test_sharpen_true_sends_query_param(mock_backend, requests_mock):
    """sharpen=True sends ?sharpen=true, without a deprecation warning."""
    job = _setup_job(mock_backend, requests_mock, "?sharpen=true")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert job.result(sharpen=True) is not None
    assert requests_mock.last_request.qs["sharpen"] == ["true"]


def test_sharpen_false_sends_query_param(mock_backend, requests_mock):
    """sharpen=False sends ?sharpen=false."""
    job = _setup_job(mock_backend, requests_mock, "?sharpen=false")
    assert job.result(sharpen=False) is not None
    assert requests_mock.last_request.qs["sharpen"] == ["false"]


# ---------------------------------------------------------------------------
# Integration: passing EM kwargs directly into backend.run()
# ---------------------------------------------------------------------------


def _mock_submit(backend, requests_mock):
    """Register a POST /jobs mock and return the path so callers can inspect requests."""
    path = backend.client.make_path("jobs")
    requests_mock.post(path, json=dummy_job_response("fake_job"), status_code=200)
    return path


def _posted_em_settings(requests_mock):
    """Return the error_mitigation block from the most-recently POSTed job payload."""
    body = json.loads(requests_mock.last_request.body)
    return body.get("settings", {}).get("error_mitigation", {})


def test_run_with_debiasing_true(mock_backend, requests_mock):
    """backend.run(circuit, debiasing=True) sends {"debiasing": true} in settings."""
    _mock_submit(mock_backend, requests_mock)
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    mock_backend.run(qc, shots=10, debiasing=True)
    assert _posted_em_settings(requests_mock) == {"debiasing": True}
