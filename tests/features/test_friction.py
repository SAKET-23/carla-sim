import numpy as np

from hybrid_av.features.friction import MU_WET_PRIOR, FrictionEstimator
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.types import ActuatorCommand, EgoState
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

GOLDEN_SKIDPAD_SHA = "0c9c8ea8e97387dce27fb704cf5305a4496a36d4eb623ceebfda54688823564d"


def _scn(route, mu=1.0, zones=(), v0=10.0):
    return Scenario("t", 0, route, None, zones, mu, (), (), (), 600.0, v0)


def _drive(mu, steps=600, steer=-0.3, throttle=0.4):
    sim = LiteSim(VehicleParams(), LongitudinalMap())
    sim.reset(_scn(RouteBuilder.straight(5000, 30), mu=mu, v0=5.0))
    est, out = FrictionEstimator(VehicleParams()), []
    for _ in range(steps):
        obs, _ = sim.step(ActuatorCommand(steer, throttle, 0.0))
        out.append(est.update(obs.ego, sim.steer_angle(), 0.05))
    return np.array(out), sim


def test_straight_no_excitation_holds_prior():
    mu_hat, _ = _drive(1.0, steer=0.0)
    np.testing.assert_allclose(mu_hat, 1.0, atol=1e-9)


def test_dry_skidpad_stays_high():
    mu_hat, _ = _drive(1.0)
    assert mu_hat.min() >= 0.9


def test_wet_slide_detected_within_1s():
    mu_hat, _ = _drive(0.35)
    onset = np.argmax(mu_hat < 0.99)  # first step the estimate moves
    assert onset > 0 and mu_hat[min(onset + 20, len(mu_hat) - 1)] <= 0.5


def test_clamped():
    est = FrictionEstimator(VehicleParams(), mu_init=5.0)
    assert est.update(EgoState(0, 0, 0, 0, 10, 0, 0), 0.0, 0.05) == 1.2


def _skidpad_inputs(steps=600):
    sim = LiteSim(VehicleParams(), LongitudinalMap())
    sim.reset(_scn(RouteBuilder.straight(5000, 30), mu=0.35, v0=5.0))
    out = []
    for _ in range(steps):
        obs, _ = sim.step(ActuatorCommand(-0.3, 0.4, 0.0))
        out.append((obs.ego, sim.steer_angle()))
    return out


def test_update_without_wetness_is_bit_identical():
    import hashlib

    est, ref = FrictionEstimator(VehicleParams()), FrictionEstimator(VehicleParams())
    inputs = _skidpad_inputs()
    a = np.array([est.update(e, d, 0.05) for e, d in inputs])
    b = np.array([ref.update(e, d, 0.05, None) for e, d in inputs])
    assert np.array_equal(a, b)
    # digest of the trace of the code before the wetness input existed (rounded: platform last-bit noise)
    assert hashlib.sha256(np.round(a, 9).tobytes()).hexdigest() == GOLDEN_SKIDPAD_SHA


def test_wetness_lowers_the_prior_only_when_unsaturated():
    ego = EgoState(0, 0, 0, 0, 10, 0, 0)
    est = FrictionEstimator(VehicleParams())
    for _ in range(180):  # 9 s = 3 tau
        mu = est.update(ego, 0.0, 0.05, wetness=1.0)
    assert abs(mu - MU_WET_PRIOR) < 0.05
    dry = FrictionEstimator(VehicleParams())
    for _ in range(180):
        mu = dry.update(ego, 0.0, 0.05, wetness=0.0)
    assert mu == 1.0


def test_saturation_still_overrides_the_cue():
    inputs = _skidpad_inputs()
    est, cued = FrictionEstimator(VehicleParams()), FrictionEstimator(VehicleParams())
    a = np.array([est.update(e, d, 0.05) for e, d in inputs])
    b = np.array([cued.update(e, d, 0.05, wetness=1.0) for e, d in inputs])
    k = int(np.argmax(a < 0.99)) + 20  # one second after the estimate starts to move
    assert abs(a[k] - b[k]) < 0.05


def _stack_mu_hat(mu, steps=60):
    """mu_hat the stack's feature path reports on a straight at `mu`, the car cruising (no slip, no excitation)."""
    from hybrid_av.mpc.controller import MPCConfig
    from hybrid_av.planning.reference import ReferenceConfig
    from hybrid_av.stack import AutonomyStack

    p, lm = VehicleParams(), LongitudinalMap()
    sim, st = LiteSim(p, lm), AutonomyStack(p, lm, MPCConfig(), ReferenceConfig())
    route = RouteBuilder.straight(5000, 13.0)
    obs = sim.reset(_scn(route, mu=mu, v0=10.0))
    st.reset(sim.route())
    out = []
    for _ in range(steps):
        out.append(st.features(obs).mu_est)
        obs, _ = sim.step(ActuatorCommand(0.0, 0.2, 0.0))
    return np.array(out)


def test_wet_straight_mu_hat_within_half_second():
    mu_hat = _stack_mu_hat(0.25)
    assert mu_hat[10] <= MU_WET_PRIOR + 1e-9, mu_hat[:12]  # 0.5 s at 20 Hz


def test_dry_straight_mu_hat_stays_one():
    np.testing.assert_allclose(_stack_mu_hat(1.0), 1.0, atol=1e-12)
