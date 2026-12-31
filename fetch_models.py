"""Download the pinned model files listed in models.manifest.json and verify them.

This is the only place model files are downloaded, it only runs
when the user asks for the research setup, and it only talks to the hosts named in the manifest.
Each file comes from a fixed revision; its sha256 is checked against the host's own record for that
revision and written to models/SHA256SUMS so later runs can detect any change.

Standard library only, so it runs before anything else is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
CHUNK = 1 << 20


def hf_expected_sha256(repo: str, revision: str) -> dict[str, tuple[str | None, int | None]]:
    """sha256 and size for every LFS file of a repo at a revision, as recorded by the host."""
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=30) as response:
        info = json.load(response)
    out: dict[str, tuple[str | None, int | None]] = {}
    for sibling in info.get("siblings", []):
        lfs = sibling.get("lfs") or {}
        out[sibling["rfilename"]] = (lfs.get("sha256"), lfs.get("size") or sibling.get("size"))
    return out


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, size: int | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    done = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        if done and response.status != 206:
            done = 0  # the server ignored the range: start over
        with partial.open("ab" if done else "wb") as fh:
            last = 0
            while chunk := response.read(CHUNK):
                fh.write(chunk)
                done += len(chunk)
                if size and done - last >= 200 * CHUNK:
                    last = done
                    print(f"    {done / 1e6:,.0f} / {size / 1e6:,.0f} MB", flush=True)
    partial.replace(dest)


def take_local(source: Path | None, relative: str, dest: Path, size: int | None) -> None:
    """Copy a file from a folder of models the user already has. It is verified like a download."""
    if source is None or dest.exists():
        return
    candidate = source / relative
    if candidate.is_file() and (not size or candidate.stat().st_size == size):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate, dest)
        print("    copied from the folder given with --from", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from",
        dest="source",
        default=None,
        help="a worker folder that already holds the files (its models\\ and vendor\\); "
        "they are copied and verified instead of downloaded",
    )
    source = parser.parse_args().source
    local = Path(source).resolve() if source else None
    manifest = json.loads((ROOT / "models.manifest.json").read_text(encoding="utf-8"))
    sums: dict[str, str] = {}
    known: dict[tuple[str, str], dict[str, tuple[str | None, int | None]]] = {}
    failed = False
    for entry in manifest["files"]:
        key = (entry["repo"], entry["revision"])
        if key not in known:
            known[key] = hf_expected_sha256(*key)
        expected, size = known[key].get(entry["path"], (None, None))
        dest = MODELS / entry["dest"]
        url = f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{entry['path']}"
        print(f"{entry['name']}: {entry['repo']}@{entry['revision'][:8]} {entry['path']}", flush=True)
        take_local(local, f"models/{entry['dest']}", dest, size)
        if not dest.exists() or (size and dest.stat().st_size != size):
            download(url, dest, size)
        actual = sha256_of(dest)
        if expected and actual != expected:
            print(f"  SHA-256 MISMATCH for {dest.name}: expected {expected}, got {actual}", file=sys.stderr)
            dest.unlink()
            failed = True
            continue
        sums[entry["dest"]] = actual
        print(f"  ok  sha256={actual[:16]}…  {dest.stat().st_size / 1e6:,.1f} MB", flush=True)
    if failed:
        return 1
    # Extras come from a host that keeps no hash record, so the manifest pins each sha256 itself.
    # A missing extra costs a feature (sharpened videos), not the renderer: warn and carry on.
    for entry in manifest.get("extras", []):
        dest = ROOT / entry["root"] / entry["dest"]
        print(f"{entry['name']}: {entry['url']}", flush=True)
        try:
            take_local(local, f"{entry['root']}/{entry['dest']}", dest, entry["size"])
            if not dest.exists() or dest.stat().st_size != entry["size"]:
                download(entry["url"], dest, entry["size"])
            actual = sha256_of(dest)
        except OSError as exc:
            print(
                f"  could not be fetched ({type(exc).__name__}); videos will not be sharpened",
                file=sys.stderr,
            )
            continue
        if actual != entry["sha256"]:
            print(
                f"  SHA-256 MISMATCH for {dest.name}: removed; videos will not be sharpened", file=sys.stderr
            )
            dest.unlink()
            continue
        if entry["root"] == "models":
            sums[entry["dest"]] = actual
        print(f"  ok  sha256={actual[:16]}…  {dest.stat().st_size / 1e6:,.1f} MB", flush=True)
    lines = [f"{digest}  {name}" for name, digest in sorted(sums.items())]
    (MODELS / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"All {len(sums)} files verified. Hashes written to {MODELS / 'SHA256SUMS'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
