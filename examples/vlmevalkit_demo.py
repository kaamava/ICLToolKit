"""Inspect available VLMEvalKit models and datasets."""

from __future__ import annotations

from icltoolkit.integrations.vlmevalkit import (
    VLMEVALKIT_BASELINE_COMMIT,
    discover_vlmevalkit,
)


def main() -> None:
    info = discover_vlmevalkit()
    print("VLMEvalKit baseline commit:", VLMEVALKIT_BASELINE_COMMIT)
    print("Installed:", info.available)
    if info.available:
        print(f"Discovered {len(info.models)} models and {len(info.datasets)} datasets.")
        print("Sample models:", info.models[:10])
        print("Sample datasets:", info.datasets[:10])
    else:
        print("Note:", info.error)


if __name__ == "__main__":
    main()
