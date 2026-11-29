"""Tests for the MuJoCo inverse-dynamics torque feasibility check and gravity-sign sanity."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from preflight_helpers import SCENE
from so101_classical_control.eval.preflight import (
    Status,
    actuator_torque_limits_from_mjcf,
    check_torque_within_limits,
    gravity_torque,
    joint_limits_from_mjcf,
)

# Value: 1e-12 N*m. Reason: mj_inverse with qvel=0 and qacc=0 is linear in opt.gravity when
# passive joint forces are zero, so identical or sign-flipped evaluations agree to IEEE-754
# float64 rounding (~1e-15 N*m; 1e-12 N*m leaves ~3 orders of magnitude margin).
INVERSE_DYNAMICS_TOL_NM = 1e-12

JOINT_LIMITS = joint_limits_from_mjcf(SCENE)
ARM_JOINTS = tuple(JOINT_LIMITS.keys())
TORQUE_LIMITS = actuator_torque_limits_from_mjcf(SCENE)


def _pose_strategy() -> st.SearchStrategy[dict[str, float]]:
    return st.fixed_dictionaries(
        {
            name: st.floats(
                min_value=low,
                max_value=high,
                allow_nan=False,
                allow_infinity=False,
            )
            for name, (low, high) in JOINT_LIMITS.items()
        }
    )


def test_actuator_torque_limits_are_read_from_mjcf() -> None:
    for joint in ARM_JOINTS:
        assert TORQUE_LIMITS[joint] is not None
        low, high = TORQUE_LIMITS[joint]
        assert low == pytest.approx(-2.94)
        assert high == pytest.approx(2.94)


@settings(max_examples=25, deadline=None)
@given(pose=_pose_strategy())
def test_zero_velocity_and_accel_inverse_torque_equals_gravity_torque(
    pose: dict[str, float],
) -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    g_q = gravity_torque(model, pose)

    data = mujoco.MjData(model)
    for name, angle in pose.items():
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[int(model.jnt_qposadr[jnt_id])] = angle
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0
    mujoco.mj_inverse(model, data)
    # Skip poses that penetrate the desk or self-collide, where mj_inverse adds contact forces.
    assume(data.ncon == 0)

    for name in pose:
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        tau_inv = float(data.qfrc_inverse[int(model.jnt_dofadr[jnt_id])])
        assert math.isclose(tau_inv, g_q[name], abs_tol=INVERSE_DYNAMICS_TOL_NM)


@settings(max_examples=25, deadline=None)
@given(pose=_pose_strategy())
def test_flipping_gravity_sign_flips_gravity_torque(pose: dict[str, float]) -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    g_pos = gravity_torque(model, pose)

    model.opt.gravity[:] = -model.opt.gravity
    g_neg = gravity_torque(model, pose)

    for name in pose:
        assert math.isclose(g_neg[name], -g_pos[name], abs_tol=INVERSE_DYNAMICS_TOL_NM)


@settings(max_examples=25, deadline=None)
@given(pose=_pose_strategy())
def test_zero_gravity_gives_zero_gravity_torque(pose: dict[str, float]) -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.gravity[:] = 0.0
    g_zero = gravity_torque(model, pose)

    for name in pose:
        assert math.isclose(g_zero[name], 0.0, abs_tol=INVERSE_DYNAMICS_TOL_NM)


def test_slow_trajectory_passes_and_fast_trajectory_fails() -> None:
    n_steps = 21
    s = np.linspace(0.0, 1.0, n_steps)
    # Smooth cubic blend between 0 and 0.5 rad on shoulder_lift.
    q_lift = 0.5 * (3 * s**2 - 2 * s**3)
    traj = {name: np.zeros(n_steps).tolist() for name in ARM_JOINTS}
    traj["shoulder_lift"] = q_lift.tolist()

    slow = check_torque_within_limits(SCENE, traj, dt_s=0.1)
    assert slow.status is Status.PASS
    assert slow.check_id == "dynamics.torque_within_limits"
    assert "feasibility check" in slow.source
    assert "not an incident-based rule" in slow.source
    assert "worst joint" in slow.message
    assert "step" in slow.message
    assert "margin" in slow.message

    # Same displacement in 10 microseconds per step -> huge acceleration -> exceeds 2.94 N*m.
    fast = check_torque_within_limits(SCENE, traj, dt_s=1e-5)
    assert fast.status is Status.FAIL
    assert "worst joint" in fast.message
    assert "step" in fast.message
    assert "margin -" in fast.message


def test_timestamps_are_supported() -> None:
    n_steps = 11
    timestamps = np.linspace(0.0, 2.0, n_steps).tolist()
    traj = {name: np.linspace(0.0, 0.2, n_steps).tolist() for name in ARM_JOINTS}
    result = check_torque_within_limits(SCENE, traj, timestamps_s=timestamps)
    assert result.status is Status.PASS


def test_missing_actuator_limit_is_reported_as_pending() -> None:
    xml = """
    <mujoco model="no_limit">
      <worldbody>
        <body name="link1" pos="0 0 0.5">
          <joint name="j1" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" size="0.02 0.2" mass="0.5"/>
        </body>
      </worldbody>
      <actuator>
        <position name="a1" joint="j1" kp="10"/>
      </actuator>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    result = check_torque_within_limits(model, {"j1": [0.0, 0.1, 0.2]}, dt_s=0.1)
    assert result.status is Status.PENDING
    assert "保留" in result.message
    assert "j1" in result.message
