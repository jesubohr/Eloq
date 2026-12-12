"""Package the built wheel for direct app integration."""
import hashlib
import json
from pathlib import Path
import sys
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if len(sys.argv) > 1 and sys.argv[1] != f"v{version}":
        raise SystemExit(f"Release tag must match package version: v{version}")
    dist = root / "dist"
    wheel = dist / f"eloq-{version}-py3-none-any.whl"
    source = dist / f"eloq-{version}.tar.gz"
    if not wheel.is_file() or not source.is_file():
        raise SystemExit("Build the wheel and source distribution first: python -m build")
    with ZipFile(wheel) as package:
        names = [name for name in package.namelist() if name.startswith("eloq/")]
        models = [name for name in names if name.endswith(".onnx")]
        if len(models) != 3:
            raise SystemExit("The wheel must contain all three ONNX models")
        for filename, selected in (
            ("eloq-runtime.zip", names),
            ("eloq-weights.zip", [name for name in names if not name.endswith(".py")]),
        ):
            with ZipFile(dist / filename, "w", compression=ZIP_DEFLATED) as archive:
                for name in sorted(selected):
                    archive.writestr(name, package.read(name))
                archive.write(root / "v2" / "README.md", "INTEGRATION.md")
    assets = [wheel, source, dist / "eloq-runtime.zip", dist / "eloq-weights.zip"]
    manifest = {
        "version": version,
        "python": ">=3.11",
        "entry_point": "from eloq import polish",
        "cli": "python -m eloq --jsonl",
        "assets": [
            {"name": path.name, "size": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in assets
        ],
    }
    manifest_path = dist / "release.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assets.append(manifest_path)
    (dist / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in assets
    ), encoding="utf-8")


if __name__ == "__main__":
    main()
