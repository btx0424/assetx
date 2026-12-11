"""``assetx`` command line."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="assetx",
        description=(
            "MJCF compose/transform toolkit. Build robots with scripts in "
            "examples/ (e.g. examples/a2_piper.py) or launch the interactive "
            "recipe editor with `assetx edit <recipe.py>`."
        ),
    )
    sub = parser.add_subparsers(dest="command")

    edit_p = sub.add_parser(
        "edit",
        help="Launch the interactive Viser recipe editor for a PARAMS-based .py recipe.",
    )
    edit_p.add_argument(
        "recipe",
        type=Path,
        help="Path to the Python recipe file defining PARAMS and build(params).",
    )
    edit_p.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Viser HTTP port (default: 8080).",
    )
    edit_p.add_argument(
        "--no-ground",
        action="store_true",
        help="Disable preview ground plane and auto-float.",
    )
    edit_p.add_argument(
        "--convex-hulls",
        action="store_true",
        help="Start with MuJoCo collision-mesh convex hull wireframes visible.",
    )

    args = parser.parse_args(argv)
    if args.command == "edit":
        from assetx.core.editor import launch_recipe_editor

        launch_recipe_editor(
            args.recipe,
            port=args.port,
            ground=not args.no_ground,
            convex_hulls=args.convex_hulls,
        )
        return

    parser.print_help()
    sys.exit(0)


if __name__ == "__main__":
    main()
