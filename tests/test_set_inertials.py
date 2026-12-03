"""SetInertials stores a full tensor as principal axes."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from assetx import MujocoAsset, SetInertials


def test_set_inertials_writes_principal_axes() -> None:
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="base_link")
    asset = MujocoAsset(Path("model.xml"), spec, Path("."))
    mass, com = 16.7, (0.0, 0.1, -0.005)
    tensor = (0.08, 0.55, 0.57, 0.01, 0.02, -0.03)
    out = SetInertials({"base_link": (mass, com, tensor)}).transform(asset)
    body = out.spec.body("base_link")
    assert float(body.mass) == mass
    np.testing.assert_allclose(body.ipos, com)
    assert int(body.explicitinertial)
    ixx, iyy, izz, ixy, ixz, iyz = tensor
    expected = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    axes = np.zeros(9)
    mujoco.mju_quat2Mat(axes, np.asarray(body.iquat, dtype=float))
    reconstructed = axes.reshape(3, 3) @ np.diag(body.inertia) @ axes.reshape(3, 3).T
    np.testing.assert_allclose(reconstructed, expected, atol=1e-9)


def test_set_inertials_missing_body() -> None:
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="base_link")
    asset = MujocoAsset(Path("model.xml"), spec, Path("."))
    try:
        SetInertials({"missing": (1.0, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0, 0.0, 0.0))}).transform(asset)
    except ValueError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected ValueError for a missing body")
