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

"""Tests for error mitigation settings serialization and result aggregation."""

import json

import pytest

from qiskit import QuantumCircuit

from qiskit_ionq.helpers import qiskit_to_ionq
from qiskit_ionq.constants import AggregationMethod, ResultFormat
from qiskit_ionq.exceptions import IonQJobError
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


def _setup_artifact_job(
    mock_backend,
    requests_mock,
    aggregation,
    result_format,
    artifact_payload,
):
    """Set up a completed job with one published per-method result artifact."""
    job_id = "artifact_job"
    artifact_id = f"{aggregation}-artifact"
    client = mock_backend.client
    response = dummy_job_response(job_id)
    response["metadata"]["shots"] = "10"
    response["output"] = {
        "error_mitigation": {
            "aggregations": {
                aggregation: {
                    "id": artifact_id,
                    "format": result_format,
                    "media_type": "application/json",
                }
            }
        }
    }
    requests_mock.get(client.make_path("jobs", job_id), json=response)
    requests_mock.get(
        client.make_path("jobs", job_id, "artifacts", artifact_id),
        json=artifact_payload,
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
# result() aggregation kwarg
# ---------------------------------------------------------------------------


def test_default_no_aggregation_param(mock_backend, requests_mock):
    """result() with no aggregation kwarg sends no aggregation query param."""
    job = _setup_job(mock_backend, requests_mock)
    assert job.result() is not None
    assert "aggregation" not in requests_mock.last_request.qs


def test_aggregation_voting_string(mock_backend, requests_mock):
    """aggregation='voting' sends ?aggregation=voting."""
    job = _setup_job(mock_backend, requests_mock, "?aggregation=voting")
    assert job.result(aggregation="voting") is not None


def test_aggregation_dnl_string(mock_backend, requests_mock):
    """aggregation='dnl' sends ?aggregation=dnl."""
    job = _setup_job(mock_backend, requests_mock, "?aggregation=dnl")
    assert job.result(aggregation="dnl") is not None


def test_aggregation_enum(mock_backend, requests_mock):
    """AggregationMethod.VOTING enum sends ?aggregation=voting."""
    job = _setup_job(mock_backend, requests_mock, "?aggregation=voting")
    assert job.result(aggregation=AggregationMethod.VOTING) is not None


def test_aggregation_dnl_enum(mock_backend, requests_mock):
    """AggregationMethod.DNL enum sends ?aggregation=dnl."""
    job = _setup_job(mock_backend, requests_mock, "?aggregation=dnl")
    assert job.result(aggregation=AggregationMethod.DNL) is not None


def test_majority_uses_legacy_endpoint_without_artifact(mock_backend, requests_mock):
    """Older jobs can retrieve their legacy sharpened results with majority."""
    job = _setup_job(mock_backend, requests_mock, "?aggregation=majority")

    result = job.result(aggregation="majority")

    assert result.get_probabilities() == {"00": 0.5, "01": 0.5}
    assert requests_mock.last_request.path.endswith(
        "/jobs/test_id/results/probabilities"
    )
    assert requests_mock.last_request.qs == {"aggregation": ["majority"]}


@pytest.mark.parametrize(
    "response_fields",
    [
        {"settings": {"error_mitigation": {"debiasing": False}}},
        {
            "settings": {"error_mitigation": {"debiasing": True}},
            "output": {"error_mitigation": {"debiasing": False}},
        },
    ],
)
def test_aggregation_rejects_disabled_debiasing(
    qpu_backend, requests_mock, response_fields
):
    """An explicit indication that debiasing was disabled prevents result requests."""
    job_id = "non_debiased"
    client = qpu_backend.client
    response = dummy_job_response(job_id, target="qpu")
    response.update(response_fields)
    requests_mock.get(client.make_path("jobs", job_id), json=response)
    job = qpu_backend.retrieve_job(job_id)

    error = f"Job {job_id} ran without debiasing"
    with pytest.raises(IonQJobError, match=error):
        job.result(aggregation=AggregationMethod.MAJORITY)
    with pytest.warns(DeprecationWarning), pytest.raises(IonQJobError, match=error):
        job.result(sharpen=True)

    assert requests_mock.call_count == 1

    requests_mock.get(
        client.make_path("jobs", job_id, "results", "probabilities"),
        json={"0": 1.0},
        complete_qs=True,
    )
    with pytest.warns(DeprecationWarning):
        assert job.result(sharpen=False).get_probabilities() == {"00": 1.0}


@pytest.mark.parametrize("noise_model", ["ideal", "forte-1"])
def test_simulator_aggregation_warns_and_returns_counts(
    simulator_backend, requests_mock, noise_model
):
    """Both aggregation arguments warn and preserve simulator result retrieval."""
    job_id = "simulated"
    client = simulator_backend.client
    response = dummy_job_response(job_id, target="simulator")
    response["noise"] = {"model": noise_model}
    response["settings"] = {"error_mitigation": {"debiasing": True}}
    response["output"] = {"error_mitigation": {"debiasing": False}}
    requests_mock.get(client.make_path("jobs", job_id), json=response)
    requests_mock.get(
        client.make_path("jobs", job_id, "results", "probabilities"),
        json={"0": 1.0},
        complete_qs=True,
    )
    job = simulator_backend.retrieve_job(job_id)

    warning = "IonQ simulator jobs run without debiasing"
    with pytest.warns(UserWarning, match=warning):
        assert job.result(aggregation="majority").get_counts() == {"00": 1234}
    with pytest.warns(DeprecationWarning), pytest.warns(UserWarning, match=warning):
        assert job.result(sharpen=True).get_counts() == {"00": 1234}


@pytest.mark.parametrize("aggregation", ["banana", "plurality"])
def test_unknown_aggregation_fails_before_request(
    mock_backend, requests_mock, aggregation
):
    """Unknown aggregation names fail locally without fetching results."""
    job = _setup_job(mock_backend, requests_mock)
    request_count = requests_mock.call_count

    with pytest.raises(
        ValueError,
        match=(
            f"Unknown aggregation method '{aggregation}'; expected one of "
            "'average', 'voting', 'dnl', 'majority'"
        ),
    ):
        job.result(aggregation=aggregation)

    assert requests_mock.call_count == request_count


@pytest.mark.parametrize(
    "aggregation,wire_state,expected_state",
    [
        (AggregationMethod.AVERAGE, "00", "00"),
        (AggregationMethod.VOTING, "10", "01"),
        (AggregationMethod.DNL, "01", "10"),
        (AggregationMethod.MAJORITY, "11", "11"),
    ],
)
def test_aggregation_uses_published_probability_artifact(
    mock_backend, requests_mock, aggregation, wire_state, expected_state
):
    """Every SDK aggregation method resolves its own published artifact."""
    payload = {"probabilities": {"registers": {"output_all": {wire_state: 1.0}}}}
    job = _setup_artifact_job(
        mock_backend,
        requests_mock,
        aggregation.value,
        ResultFormat.PROBABILITIES_V2.value,
        payload,
    )

    result = job.result(aggregation=aggregation)

    assert result.get_counts() == {expected_state: 10}
    assert result.get_probabilities() == {expected_state: 1.0}
    assert requests_mock.last_request.path.endswith(
        f"/jobs/artifact_job/artifacts/{aggregation.value}-artifact"
    )


@pytest.mark.parametrize(
    "aggregation", [AggregationMethod.VOTING, AggregationMethod.MAJORITY]
)
def test_aggregation_uses_published_histogram_counts(
    mock_backend, requests_mock, aggregation
):
    """Histogram-v2 counts are preserved exactly and normalized for probabilities."""
    payload = {"histogram": {"registers": {"output_all": {"00": 3, "10": 9}}}}
    job = _setup_artifact_job(
        mock_backend,
        requests_mock,
        aggregation.value,
        ResultFormat.HISTOGRAM_V2.value,
        payload,
    )

    result = job.result(aggregation=aggregation)

    assert result.get_counts() == {"00": 3, "01": 9}
    assert result.get_probabilities() == {"00": 0.25, "01": 0.75}
    assert result.results[0].shots == 12


def test_multi_circuit_aggregation_uses_each_child_artifact(
    mock_backend, requests_mock
):
    """Multi-circuit aggregation reads the selected artifact from every child."""
    parent_id = "artifact_parent"
    child_ids = ["artifact_child_0", "artifact_child_1"]
    client = mock_backend.client
    parent = dummy_job_response(parent_id, children=child_ids)
    parent["metadata"]["shots"] = "10"
    requests_mock.get(client.make_path("jobs", parent_id), json=parent)

    for index, (child_id, wire_state) in enumerate(zip(child_ids, ["00", "10"])):
        artifact_id = f"dnl-artifact-{index}"
        child = dummy_job_response(child_id)
        child["output"] = {
            "error_mitigation": {
                "aggregations": {
                    "dnl": {
                        "id": artifact_id,
                        "format": ResultFormat.HISTOGRAM_V2.value,
                        "media_type": "application/json",
                    }
                }
            }
        }
        requests_mock.get(client.make_path("jobs", child_id), json=child)
        requests_mock.get(
            client.make_path("jobs", child_id, "artifacts", artifact_id),
            json={"histogram": {"registers": {"output_all": {wire_state: 10}}}},
        )

    result = ionq_job.IonQJob(mock_backend, parent_id).result(
        aggregation=AggregationMethod.DNL
    )

    assert result.get_counts(0) == {"00": 10}
    assert result.get_counts(1) == {"01": 10}


def test_multi_circuit_aggregation_rejects_non_debiased_child(
    mock_backend, requests_mock
):
    """Child metadata identifies a non-debiased circuit when parent metadata is silent."""
    client = mock_backend.client
    parent = dummy_job_response("parent", children=["child_0", "child_1"])
    child = dummy_job_response("child_0")
    child["output"] = {"error_mitigation": {"debiasing": False}}
    requests_mock.get(client.make_path("jobs", "parent"), json=parent)
    requests_mock.get(client.make_path("jobs", "child_0"), json=child)

    job = ionq_job.IonQJob(mock_backend, "parent")
    with pytest.raises(IonQJobError, match="Job child_0 ran without debiasing"):
        job.result(aggregation="majority")

    assert requests_mock.call_count == 2


def test_sharpen_true_deprecated_maps_to_majority(mock_backend, requests_mock):
    """Without an artifact, sharpen=True requests the legacy majority result."""
    job = _setup_job(mock_backend, requests_mock, "?aggregation=majority")
    with pytest.warns(
        DeprecationWarning,
        match=r'March 2027\. Use aggregation="majority" instead of sharpen=True',
    ):
        result = job.result(sharpen=True)
    assert result is not None
    assert requests_mock.last_request.qs == {"aggregation": ["majority"]}


def test_sharpen_true_uses_majority_artifact(mock_backend, requests_mock):
    """With a Majority artifact, sharpen=True preserves its histogram counts."""
    job = _setup_artifact_job(
        mock_backend,
        requests_mock,
        "majority",
        ResultFormat.HISTOGRAM_V2.value,
        {"histogram": {"registers": {"output_all": {"00": 12}}}},
    )

    with pytest.warns(DeprecationWarning, match="sharpen parameter is deprecated"):
        result = job.result(sharpen=True)

    assert result.get_counts() == {"00": 12}
    assert requests_mock.last_request.path.endswith("/artifacts/majority-artifact")


def test_sharpen_false_deprecated_no_aggregation(mock_backend, requests_mock):
    """sharpen=False also emits DeprecationWarning but sends no aggregation param."""
    job = _setup_job(mock_backend, requests_mock)
    with pytest.warns(
        DeprecationWarning, match="Omit sharpen if you currently pass sharpen=False"
    ):
        result = job.result(sharpen=False)
    assert result is not None
    assert "aggregation" not in requests_mock.last_request.qs


def test_client_get_results_sharpen_positional_back_compat(mock_backend, requests_mock):
    """IonQClient.get_results still accepts sharpen positionally, mapping True
    to aggregation='majority' with a DeprecationWarning."""
    client = mock_backend.client
    job_id = "test_id"
    # Relative URL as returned by the v0.4 API in a job's results block.
    results_url = f"/v0.4/jobs/{job_id}/results/probabilities"
    requests_mock.get(
        client.make_path("jobs", job_id, "results", "probabilities")
        + "?aggregation=majority",
        status_code=200,
        json={"0": 0.5, "1": 0.5},
    )
    with pytest.warns(
        DeprecationWarning,
        match=r'March 2027\. Use aggregation="majority" instead of sharpen=True',
    ):
        result = client.get_results(results_url, True)
    assert result == {"0": 0.5, "1": 0.5}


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
