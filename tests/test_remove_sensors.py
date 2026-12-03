"""Named and unnamed sensors are stripped by RemoveSensors."""

from __future__ import annotations

from pathlib import Path

import mujoco

from assetx import MujocoAsset, RemoveSensors


def _asset(xml: str) -> MujocoAsset:
    return MujocoAsset(Path("model.xml"), mujoco.MjSpec.from_string(xml), Path("."))


_MODEL = """
<mujoco>
  <worldbody>
    <body name="base">
      <geom type="sphere" size="0.1"/>
      <site name="imu"/>
    </body>
  </worldbody>
  <sensor>
    <accelerometer site="imu"/>
    <gyro site="imu" name="imu_gyro"/>
  </sensor>
</mujoco>
"""


def test_remove_all_sensors_includes_unnamed() -> None:
    names = {sensor.name for sensor in _asset(_MODEL).spec.sensors}
    assert "" in names
    assert "imu_gyro" in names
    out = RemoveSensors(names=[".*"]).transform(_asset(_MODEL))
    assert list(out.spec.sensors) == []


def test_specific_pattern_keeps_unnamed() -> None:
    out = RemoveSensors(names=["imu_gyro"]).transform(_asset(_MODEL))
    leftover = [sensor.name for sensor in out.spec.sensors]
    assert leftover == [""]
