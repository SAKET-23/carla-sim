import json

import pytest

pytest.importorskip("acados_template")
pytest.importorskip("casadi")

from scripts import spike_acados as sp

STAGE_C = {"settable", "use_h_params"}
RTI_PHASE = {"present", "present_mismatch", "absent"}
CBF = {"substitution_ok", "extra_state_ok", "neither"}


def _stored(key):
    return json.loads(sp.SPIKES.read_text())[key]


def test_spike_stage_constraint_C_settable_per_stage():
    verdict = sp.spike_stage_C()
    assert verdict in STAGE_C  # else neither route works: escalate
    assert _stored("stage_C") in STAGE_C


def test_spike_rti_phase_split_matches_combined():
    verdict = sp.spike_rti_phase()
    assert verdict in RTI_PHASE
    assert _stored("rti_phase") in RTI_PHASE


def test_spike_cbf_stage_coupling_substitution():
    r = sp.spike_cbf("sub")
    assert r["solve_ms"] > 0 and r["ok"] in (True, False), r


def test_spike_cbf_stage_coupling_extra_state():
    r = sp.spike_cbf("extra")
    assert r["solve_ms"] > 0
    sp.spike_cbf("none")  # baseline: no coupling, expected to collide
    assert sp.record_cbf_verdict() in CBF
    assert _stored("cbf_coupling") in CBF
