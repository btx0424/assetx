"""Build Boston Dynamics Spot and Spot+arm MJCF from mujoco_menagerie."""

from __future__ import annotations

import argparse
from pathlib import Path

from assetx import (
    MujocoAsset,
    add_editor_cli_options,
    launch_preview,
    run_editor_if_requested,
)
from assetx.core.transforms import (
    AddDummyBody,
    ApproximateWithCapsule,
    Compose,
    GeomsToBody,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveSceneSettings,
    RemoveSensors,
    RenameBodies,
    Transform,
)
from assetx.fetch import add_fetch_argument, fetch_method_from_args
from assetx.vendor import fetch_vendor

_ARTIFACTS = Path("artifacts")

MENAGERIE_SPOT = (
    "https://github.com/google-deepmind/mujoco_menagerie/tree/"
    "71f066ad0be9cd271f7ed58c030243ef157af9f4/boston_dynamics_spot"
)

PARAMS = {
    "uleg_capsules": {
        "radius_scale": 0.6,
        "coverage_quantile": 0.95,
    },
    "lleg_capsules": {
        "radius_scale": 0.9,
        "coverage_quantile": 0.95,
    },
    "arm_capsules": {
        "radius_scale": 1.0,
        "coverage_quantile": 0.95,
    },
    "grasp_point": {
        "pos": [0.18, 0.0, -0.02],
    },
}

_VENDOR_CACHE: dict[str, Path] = {}


def _vendor_dir() -> Path:
    cached = _VENDOR_CACHE.get("dir")
    if cached is None:
        cached = fetch_vendor(MENAGERIE_SPOT)
        _VENDOR_CACHE["dir"] = cached
    return cached


def _base_transforms(params: dict[str, dict[str, object]] = PARAMS) -> list[Transform]:
    uleg = params["uleg_capsules"]
    lleg = params["lleg_capsules"]
    return [
        NormalizeGeomNames(),
        NormalizeJointNames(),
        RemoveSensors(names=[".*"]),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        RenameBodies({"body": "base_link"}),
        *(
            GeomsToBody([leg.upper()], f"{leg}_foot", mass=0.05)
            for leg in ("fl", "fr", "hl", "hr")
        ),
        ApproximateWithCapsule(
            [[f"{leg}_uleg_collision0"] for leg in ("fl", "fr", "hl", "hr")],
            names=[f"{leg}_uleg_collision0" for leg in ("fl", "fr", "hl", "hr")],
            replace=True,
            coverage_quantile=float(uleg["coverage_quantile"]),
            radius_scale=float(uleg["radius_scale"]),
            param="uleg_capsules",
        ),
        ApproximateWithCapsule(
            [[f"{leg}_lleg_collision0"] for leg in ("fl", "fr", "hl", "hr")],
            names=[f"{leg}_lleg_collision0" for leg in ("fl", "fr", "hl", "hr")],
            replace=True,
            coverage_quantile=float(lleg["coverage_quantile"]),
            radius_scale=float(lleg["radius_scale"]),
            param="lleg_capsules",
        ),
    ]


def build_spot(
    vendor_dir: Path,
    params: dict[str, dict[str, object]] = PARAMS,
) -> MujocoAsset:
    return Compose(_base_transforms(params)).transform(
        MujocoAsset.from_file(vendor_dir / "spot.xml")
    )


def build_spot_arm(
    vendor_dir: Path,
    params: dict[str, dict[str, object]] = PARAMS,
) -> MujocoAsset:
    arm = params["arm_capsules"]
    grasp = params["grasp_point"]
    return Compose(
        [
            *_base_transforms(params),
            ApproximateWithCapsule(
                [["arm_link_hr0_collision0"], ["arm_link_el1_collision0"]],
                names=["arm_link_hr0_collision0", "arm_link_el1_collision0"],
                replace=True,
                coverage_quantile=float(arm["coverage_quantile"]),
                radius_scale=float(arm["radius_scale"]),
                param="arm_capsules",
            ),
            AddDummyBody(
                parent_path="arm_link_wr1",
                name="grasp_point",
                pos=tuple(float(x) for x in grasp["pos"]),  # type: ignore[arg-type]
                align_to="world",
                marker_size=0.01,
                rgba=(1.0, 0.0, 0.0, 0.6),
                param="grasp_point",
            ),
        ]
    ).transform(MujocoAsset.from_file(vendor_dir / "spot_arm.xml"))


def build(params: dict[str, dict[str, object]] = PARAMS) -> MujocoAsset:
    """Recipe entrypoint for ``assetx edit examples/spot.py`` (quadruped capsules)."""
    return build_spot(_vendor_dir(), params=params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        action="store_true",
        help="Build spot_arm (with grasp_point) instead of spot.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: artifacts/spot or artifacts/spot_arm).",
    )
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument(
        "--viser",
        action="store_true",
        help="Use the Viser browser preview instead of the MuJoCo viewer.",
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
    add_editor_cli_options(parser)
    add_fetch_argument(parser)
    args = parser.parse_args()
    if run_editor_if_requested(args, __file__):
        return

    vendor_dir = fetch_vendor(MENAGERIE_SPOT, method=fetch_method_from_args(args))
    if args.arm:
        robot = build_spot_arm(vendor_dir)
        out = args.output or _ARTIFACTS / "spot_arm"
    else:
        robot = build_spot(vendor_dir)
        out = args.output or _ARTIFACTS / "spot"
    saved = robot.save(out)
    print(saved.xml_path)

    if args.no_viewer:
        return
    launch_preview(
        robot,
        viewer="viser" if args.viser else "mujoco",
        port=args.port,
        convex_hulls=args.convex_hulls,
    )


if __name__ == "__main__":
    main()
