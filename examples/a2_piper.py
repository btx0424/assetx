from __future__ import annotations

import argparse
from pathlib import Path

from assetx import (
    AddDummyBody,
    Compose,
    EditBodies,
    GeomsToBody,
    MujocoAsset,
    NormalizeGeomNames,
    RemoveActuators,
    RemoveSensors,
    RenameBodies,
    ReplaceCylinderWithCapsule,
    assemble,
)
from assetx.fetch import download_github_dir, add_fetch_argument, fetch_method_from_args

_ARTIFACTS = Path("artifacts")
_VENDOR = _ARTIFACTS / "vendor"

# Subdirectory-only fetches (no full-repo clone / no git history).
A2_GITHUB = (
    "https://github.com/unitreerobotics/unitree_ros/tree/master/robots/a2_description"
)
A2_FILE = "a2.xml"

PIPER_GITHUB = (
    "https://github.com/google-deepmind/mujoco_menagerie/tree/main/agilex_piper"
)
PIPER_FILE = "piper.xml"

PARAMS = {
    "arm_mount": {
        "pos": [0.05, 0.0, 0.1],
        "rpy": [0.0, 0.0, 0.0],
    },
    "grasp_point": {
        "pos": [0.1, 0.0, 0.0],
    },
}

_VENDOR_CACHE: dict[str, MujocoAsset] = {}


def load_a2(xml_path: str | Path) -> MujocoAsset:
    asset = MujocoAsset.from_file(xml_path)
    # sensors and actuators should be added by downstream applications
    # do not hard-code in the xml
    transform = Compose([
        RemoveSensors(names=[".*pos", ".*torque", "imu.*"]),
        RemoveActuators(names=[".*"]),
    ])
    return transform.transform(asset)

def load_piper(xml_path: str | Path) -> MujocoAsset:
    asset = MujocoAsset.from_file(xml_path)
    transform = RemoveActuators(names=[".*"])
    return transform.transform(asset)


def build_a2_piper(
    base: MujocoAsset,
    arm: MujocoAsset,
    params: dict[str, dict[str, list[float]]] = PARAMS,
) -> MujocoAsset:
    arm_mount = params["arm_mount"]
    grasp_point = params["grasp_point"]
    asset = assemble(
        parent=base,
        child=arm,
        parent_link="base_link",
        child_prefix="arm_",
        translation=tuple(arm_mount["pos"]),
        rotation=tuple(arm_mount.get("rpy", (0.0, 0.0, 0.0))),
        param="arm_mount",
    )
    transform = Compose(
        [
            NormalizeGeomNames(),
            ReplaceCylinderWithCapsule(),
            EditBodies("arm_.*", gravcomp=0),
            RenameBodies(
                {
                    "arm_link7": "gripper_right",
                    "arm_link8": "gripper_left",
                    "arm_link6": "gripper_base",
                }
            ),
            AddDummyBody(
                parent_path="gripper_base",
                name="grasp_point",
                pos=tuple(grasp_point["pos"]),
                align_to="world",
                marker_size=0.01,
                rgba=(1.0, 0.0, 0.0, 0.6),
                param="grasp_point",
            ),
            GeomsToBody(["FL_calf_collision4", "FL_calf_visual1"], "FL_foot", mass=0.05),
            GeomsToBody(["FR_calf_collision4", "FR_calf_visual1"], "FR_foot", mass=0.05),
            GeomsToBody(["RL_calf_collision4", "RL_calf_visual1"], "RL_foot", mass=0.05),
            GeomsToBody(["RR_calf_collision4", "RR_calf_visual1"], "RR_foot", mass=0.05),
        ]
    )
    return transform.transform(asset)


def build(params: dict[str, dict[str, list[float]]] = PARAMS) -> MujocoAsset:
    """Recipe entrypoint for ``assetx edit examples/a2_piper.py``."""
    if "base" not in _VENDOR_CACHE:
        a2_xml = _resolve_mjcf(
            None,
            github_url=A2_GITHUB,
            vendor_dirname="a2_description",
            relative_xml=A2_FILE,
            force_download=False,
        )
        _VENDOR_CACHE["base"] = load_a2(a2_xml)
    if "arm" not in _VENDOR_CACHE:
        piper_xml = _resolve_mjcf(
            None,
            github_url=PIPER_GITHUB,
            vendor_dirname="agilex_piper",
            relative_xml=PIPER_FILE,
            force_download=False,
        )
        _VENDOR_CACHE["arm"] = load_piper(piper_xml)
    return build_a2_piper(_VENDOR_CACHE["base"], _VENDOR_CACHE["arm"], params=params)


def _resolve_mjcf(
    local: Path | None,
    *,
    github_url: str,
    vendor_dirname: str,
    relative_xml: str,
    force_download: bool,
    fetch_method: str | None = None,
) -> Path:
    if local is not None:
        path = local.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Local MJCF path not found: {path}")
        return path

    dest = _VENDOR / vendor_dirname
    cached = dest.exists() and any(dest.rglob("*")) and not force_download
    if cached:
        print(f"Using cached vendor asset: {dest}")
    else:
        print(f"Fetching {github_url} -> {dest}")
    download_github_dir(github_url, dest, force=force_download, method=fetch_method)

    xml_path = dest / relative_xml
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Expected MJCF at {xml_path} after fetching {github_url}"
        )
    return xml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build an A2 + Piper MJCF asset. "
            "If --a2/--piper are omitted, download vendor folders into artifacts/vendor/."
        )
    )
    parser.add_argument(
        "--a2",
        type=Path,
        default=None,
        help="Local A2 MJCF file (default: download unitree a2_description).",
    )
    parser.add_argument(
        "--piper",
        type=Path,
        default=None,
        help="Local Piper MJCF file (default: download mujoco_menagerie agilex_piper).",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download vendor assets even if artifacts/vendor/ already has them.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ARTIFACTS / "a2_piper",
        help="Output directory for the assembled model.",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Skip the MuJoCo viewer after export.",
    )
    parser.add_argument(
        "--viser",
        action="store_true",
        help="Use the Viser browser preview instead of the MuJoCo viewer.",
    )
    parser.add_argument(
        "--edit",
        action="store_true",
        help="Open the interactive Viser recipe editor for this script.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Viser HTTP port when --viser or --edit is set (default: 8080).",
    )
    parser.add_argument(
        "--convex-hulls",
        action="store_true",
        help="With --viser/--edit, show MuJoCo collision-mesh convex hull wireframes.",
    )
    add_fetch_argument(parser)
    args = parser.parse_args()
    if args.edit:
        from assetx import launch_recipe_editor

        launch_recipe_editor(
            __file__,
            port=args.port,
            convex_hulls=args.convex_hulls,
        )
        return
    fetch_method = fetch_method_from_args(args)

    a2_xml = _resolve_mjcf(
        args.a2,
        github_url=A2_GITHUB,
        vendor_dirname="a2_description",
        relative_xml=A2_FILE,
        force_download=args.force_download,
        fetch_method=fetch_method,
    )
    piper_xml = _resolve_mjcf(
        args.piper,
        github_url=PIPER_GITHUB,
        vendor_dirname="agilex_piper",
        relative_xml=PIPER_FILE,
        force_download=args.force_download,
        fetch_method=fetch_method,
    )
    print(f"Using A2: {a2_xml}")
    print(f"Using Piper: {piper_xml}")

    robot = build_a2_piper(load_a2(a2_xml), load_piper(piper_xml))
    saved = robot.save(args.output)
    print(saved.xml_path)

    if args.no_viewer:
        return

    from assetx import launch_preview

    launch_preview(
        robot,
        viewer="viser" if args.viser else "mujoco",
        port=args.port,
        convex_hulls=args.convex_hulls,
    )


if __name__ == "__main__":
    main()
