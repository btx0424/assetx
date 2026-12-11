from __future__ import annotations

from pathlib import Path
import textwrap

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as sRot

from assetx import (
    AddDummyBody,
    AddSite,
    Compose,
    EditablePose,
    MujocoAsset,
    RenameBodies,
    assemble,
    compile_for_preview,
    read_recipe_params,
    write_recipe_params,
)
from assetx.core.editor import (
    build_recipe_asset,
    descendant_body_ids,
    load_recipe_module,
    target_world_pose,
    world_to_param_pose,
)
from assetx.core.preview import _float_above_ground


_BASE_XML = """\
<mujoco model="base">
  <worldbody>
    <body name="base_link" pos="0 0 0">
      <freejoint/>
      <inertial pos="0 0 0" mass="5" diaginertia="0.1 0.1 0.1"/>
      <geom name="base_box" type="box" size="0.2 0.15 0.05"/>
      <body name="rotated_mount" pos="0.1 0 0.05" euler="0 0 90">
        <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
        <geom name="mount_box" type="box" size="0.05 0.05 0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_ARM_XML = """\
<mujoco model="arm">
  <worldbody>
    <body name="arm_root" pos="0 0 0">
      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
      <geom name="arm_base" type="cylinder" size="0.03 0.05"/>
      <body name="link1" pos="0 0 0.1" euler="0 45 0">
        <joint name="j1" type="hinge" axis="0 0 1" range="-1 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 0 0 0.1" size="0.02"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _make_assets(tmp_path: Path) -> tuple[MujocoAsset, MujocoAsset]:
    base_xml = tmp_path / "base.xml"
    arm_xml = tmp_path / "arm.xml"
    base_xml.write_text(_BASE_XML, encoding="utf-8")
    arm_xml.write_text(_ARM_XML, encoding="utf-8")
    return MujocoAsset.from_file(base_xml), MujocoAsset.from_file(arm_xml)


def test_params_ast_roundtrip_preserves_surrounding_code(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.py"
    original = textwrap.dedent(
        """\
        # Header comment with UTF-8 dash — kept intact!
        from pathlib import Path

        PARAMS: dict = {
            "arm_mount": {
                "pos": [0.05, 0.0, 0.10],
                "rpy": [0.0, 0.0, 0.0],
            },
            "grasp_point": {
                "pos": [0.1, 0.0, 0.0],
            },
        }

        # Derived helper — must not be touched by write_recipe_params.
        def derived_offset(p):
            return p["arm_mount"]["pos"][2] + 0.02
        """
    )
    recipe.write_text(original, encoding="utf-8")

    params = read_recipe_params(recipe)
    assert params["arm_mount"]["pos"] == [0.05, 0.0, 0.1]
    assert params["grasp_point"]["pos"] == [0.1, 0.0, 0.0]

    params["arm_mount"]["pos"] = [0.123456, -0.0, 0.2]
    params["arm_mount"]["rpy"] = [0.1, -0.2, 0.3]
    write_recipe_params(recipe, params, precision=4)

    updated_text = recipe.read_text(encoding="utf-8")
    assert "# Header comment with UTF-8 dash — kept intact!" in updated_text
    assert "# Derived helper — must not be touched by write_recipe_params." in updated_text
    assert "def derived_offset(p):" in updated_text
    assert "-0.0" not in updated_text

    reread = read_recipe_params(recipe)
    assert reread["arm_mount"]["pos"] == [0.1235, 0.0, 0.2]
    assert reread["arm_mount"]["rpy"] == [0.1, -0.2, 0.3]
    assert reread["grasp_point"]["pos"] == [0.1, 0.0, 0.0]


def test_read_params_missing_raises(tmp_path: Path) -> None:
    recipe = tmp_path / "no_params.py"
    recipe.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PARAMS"):
        read_recipe_params(recipe)


def test_editable_poses_metadata_and_rename(tmp_path: Path) -> None:
    base, arm = _make_assets(tmp_path)
    robot = assemble(
        base,
        arm,
        parent_link="rotated_mount",
        child_prefix="arm_",
        translation=(0.05, -0.02, 0.10),
        rotation=(0.1, -0.2, 0.3),
        param="arm_mount",
    )
    robot = Compose(
        [
            RenameBodies({"arm_link1": "wrist", "arm_arm_root": "arm_base"}),
            AddDummyBody(
                parent_path="wrist",
                name="grasp_point",
                pos=(0.08, 0.01, -0.02),
                align_to="world",
                param="grasp_point",
            ),
            AddDummyBody(
                parent_path="wrist",
                name="local_marker",
                pos=(0.0, 0.0, 0.05),
                align_to=None,
                param="local_marker",
            ),
            AddSite(
                body_path="wrist",
                name="tip_site",
                pos=(0.02, 0.03, 0.04),
                param="tip_site",
            ),
        ]
    ).transform(robot)

    poses: list[EditablePose] = robot.metadata["editable_poses"]
    assert [p.param for p in poses] == [
        "arm_mount",
        "grasp_point",
        "local_marker",
        "tip_site",
    ]
    assert poses[0] == EditablePose(
        param="arm_mount",
        kind="body",
        target="arm_base",
        parent="rotated_mount",
        align_to=None,
        has_rotation=True,
    )
    assert poses[1] == EditablePose(
        param="grasp_point",
        kind="body",
        target="grasp_point",
        parent="wrist",
        align_to="world",
        has_rotation=False,
    )
    assert poses[2].has_rotation is True
    assert poses[2].align_to is None
    assert poses[3] == EditablePose(
        param="tip_site",
        kind="site",
        target="tip_site",
        parent="wrist",
        align_to=None,
        has_rotation=True,
    )


def test_world_to_param_pose_roundtrip_all_frames(tmp_path: Path) -> None:
    base, arm = _make_assets(tmp_path)
    t_mount = (0.05, -0.02, 0.10)
    r_mount = (0.15, -0.25, 0.35)
    p_world = (0.08, 0.01, -0.03)
    p_body_aligned = (0.04, -0.05, 0.02)
    p_site = (0.02, 0.03, 0.04)
    r_site = (0.2, 0.1, -0.3)
    q_site = tuple(float(x) for x in sRot.from_euler("xyz", r_site).as_quat(scalar_first=True))

    robot = assemble(
        base,
        arm,
        parent_link="rotated_mount",
        child_prefix="arm_",
        translation=t_mount,
        rotation=r_mount,
        param="arm_mount",
    )
    robot = Compose(
        [
            AddDummyBody(
                parent_path="arm_link1",
                name="grasp_world",
                pos=p_world,
                align_to="world",
                param="grasp_world",
            ),
            AddDummyBody(
                parent_path="arm_link1",
                name="grasp_mount_aligned",
                pos=p_body_aligned,
                align_to="rotated_mount",
                param="grasp_mount_aligned",
            ),
            AddSite(
                body_path="arm_link1",
                name="tip_site",
                pos=p_site,
                quat=q_site,
                param="tip_site",
            ),
        ]
    ).transform(robot)

    model = compile_for_preview(robot.spec, lighting=True, ground=True)
    data = mujoco.MjData(model)
    _float_above_ground(model, data, clearance=0.1)
    mujoco.mj_forward(model, data)

    poses = {p.param: p for p in robot.metadata["editable_poses"]}

    # 1. assemble (parent rotated_mount frame)
    pos_w, wxyz_w = target_world_pose(model, data, poses["arm_mount"])
    recovered = world_to_param_pose(model, data, poses["arm_mount"], pos_w, wxyz_w, precision=6)
    np.testing.assert_allclose(recovered["pos"], t_mount, atol=1e-5)
    np.testing.assert_allclose(recovered["rpy"], r_mount, atol=1e-5)

    # 2. AddDummyBody(align_to="world")
    pos_w, wxyz_w = target_world_pose(model, data, poses["grasp_world"])
    recovered = world_to_param_pose(model, data, poses["grasp_world"], pos_w, wxyz_w, precision=6)
    np.testing.assert_allclose(recovered["pos"], p_world, atol=1e-5)
    assert "rpy" not in recovered

    # 3. AddDummyBody(align_to="rotated_mount")
    pos_w, wxyz_w = target_world_pose(model, data, poses["grasp_mount_aligned"])
    recovered = world_to_param_pose(
        model, data, poses["grasp_mount_aligned"], pos_w, wxyz_w, precision=6
    )
    np.testing.assert_allclose(recovered["pos"], p_body_aligned, atol=1e-5)

    # 4. AddSite (parent arm_link1 frame)
    pos_w, wxyz_w = target_world_pose(model, data, poses["tip_site"])
    recovered = world_to_param_pose(model, data, poses["tip_site"], pos_w, wxyz_w, precision=6)
    np.testing.assert_allclose(recovered["pos"], p_site, atol=1e-5)
    np.testing.assert_allclose(recovered["rpy"], r_site, atol=1e-5)

    # 5. Descendant body ids
    arm_root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_arm_root")
    desc = descendant_body_ids(model, arm_root_id)
    desc_names = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) for bid in desc
    }
    assert desc_names == {
        "arm_arm_root",
        "arm_link1",
        "grasp_world",
        "grasp_mount_aligned",
    }


def test_load_and_reload_recipe_module(tmp_path: Path) -> None:
    _make_assets(tmp_path)
    recipe = tmp_path / "my_recipe.py"
    recipe.write_text(
        textwrap.dedent(
            f"""\
            from pathlib import Path
            from assetx import AddDummyBody, MujocoAsset, assemble

            PARAMS = {{
                "arm_mount": {{
                    "pos": [0.05, 0.0, 0.1],
                    "rpy": [0.0, 0.0, 0.0],
                }},
            }}

            def build(params=PARAMS):
                base = MujocoAsset.from_file({str(tmp_path / "base.xml")!r})
                arm = MujocoAsset.from_file({str(tmp_path / "arm.xml")!r})
                return assemble(
                    base,
                    arm,
                    parent_link="base_link",
                    child_prefix="arm_",
                    translation=tuple(params["arm_mount"]["pos"]),
                    rotation=tuple(params["arm_mount"]["rpy"]),
                    param="arm_mount",
                )
            """
        ),
        encoding="utf-8",
    )

    mod = load_recipe_module(recipe)
    params = read_recipe_params(recipe)
    asset = build_recipe_asset(mod, params)
    model = asset.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_arm_root")
    np.testing.assert_allclose(data.xpos[bid], [0.05, 0.0, 0.1], atol=1e-6)

    # Save updated PARAMS and reload.
    params["arm_mount"]["pos"] = [0.25, -0.1, 0.3]
    write_recipe_params(recipe, params)
    mod2 = load_recipe_module(recipe)
    params2 = read_recipe_params(recipe)
    asset2 = build_recipe_asset(mod2, params2)
    model2 = asset2.spec.compile()
    data2 = mujoco.MjData(model2)
    mujoco.mj_forward(model2, data2)
    bid2 = mujoco.mj_name2id(model2, mujoco.mjtObj.mjOBJ_BODY, "arm_arm_root")
    np.testing.assert_allclose(data2.xpos[bid2], [0.25, -0.1, 0.3], atol=1e-6)
