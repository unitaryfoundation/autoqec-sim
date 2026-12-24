"""Duration idles: the emitted channel has the coherence times it is given,
and unphysical coherence times are rejected."""

import math

import pytest
import stim

from autoqec_sim import noise as nm
from autoqec_sim.noise import presets

T_MEAS = 3.5e-6
# qubit 1 idles for one measurement layer; its idle channel is the only one
MEAS_LAYER = stim.Circuit("M 0")


def idle_args(profile, scale=1.0):
    noisy = nm.apply(MEAS_LAYER, profile, scale, idle_qubits=[1])
    (channel,) = [i for i in noisy if i.name == "PAULI_CHANNEL_1"]
    return channel.gate_args_copy()


def duration_profile(**idle):
    params = nm.Params(p2=None, p1=None, p_reset=None, p_meas=None, t_meas=T_MEAS,
                       idle=nm.Idle(kind="duration", **idle))
    return nm.Profile("duration", params)


def test_heron_measurement_layer():
    px, py, pz = idle_args(presets.heron(graph=None))
    assert px == py == pytest.approx(4.108e-3, rel=1e-3)
    assert pz == pytest.approx(1.047e-2, rel=1e-3)
    # X decays at 2 (py + pz) / t = 1 / T2 and Z at 2 (px + py) / t = 1 / T1
    assert T_MEAS / (2 * (py + pz)) == pytest.approx(120e-6)
    assert T_MEAS / (2 * (px + py)) == pytest.approx(213e-6)


def test_t2_at_twice_t1_is_pure_amplitude_damping():
    prof = duration_profile(T1=100e-6, T2=200e-6)
    px, py, pz = idle_args(prof)
    assert px == py == pytest.approx(T_MEAS / 400e-6)
    assert pz == 0
    # stim has no exact DEM conversion for a zero Z component
    assert not prof.dem_exact
    c = stim.Circuit("RX 1\nTICK\nM 0\nTICK\nMX 1\nDETECTOR rec[-1]")
    noisy = nm.apply(c, prof, 1.0)
    with pytest.raises(ValueError):
        nm.dem(noisy, approximate=False)
    assert nm.mechanism_count(nm.dem(noisy)) > 0


def test_t_phi_is_the_pure_dephasing_time():
    assert idle_args(duration_profile(T1=10.0, T_phi=1.0)) == pytest.approx(
        [T_MEAS / 40, T_MEAS / 40, T_MEAS / 2])


def test_forte_keeps_the_ion_noise_rates():
    """Runs without the qldpc-challenge checkout that test_ion_equivalence needs."""
    r = nm.scaled(presets.FORTE, 0.25)
    assert r["z_rate"] == 0.25 / (2.0 * 1.0)
    assert r["xy_rate"] == 0.25 / (4.0 * 10.0)


@pytest.mark.parametrize("bad", [0.0, -1e-4, math.nan, math.inf])
@pytest.mark.parametrize("key", ["T1", "T2", "T_phi"])
def test_coherence_times_must_be_positive_and_finite(key, bad):
    times = {"T1": 1e-4, "T_phi" if key == "T_phi" else "T2": 1e-4}
    nm.Idle(kind="duration", **times)
    with pytest.raises(ValueError):
        nm.Idle(kind="duration", **{**times, key: bad})


@pytest.mark.parametrize("times", [
    dict(T1=1e-4, T2=2.001e-4),
    dict(T1=1e-4),
    dict(T2=1e-4),
    dict(T1=1e-4, T2=1e-4, T_phi=1e-4),
], ids=["T2 > 2 T1", "no T2", "no T1", "T2 and T_phi"])
def test_inconsistent_coherence_times_are_rejected(times):
    with pytest.raises(ValueError):
        nm.Idle(kind="duration", **times)
