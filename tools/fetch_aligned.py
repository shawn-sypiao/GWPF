"""Fetch and verify the versioned GWPF inputs before installing them."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile


ASSET_CONFIG = Path(__file__).with_name("release_asset.json")
MANIFEST = "GWPF_ALIGNED_MANIFEST.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as source, path.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024**2)
            return
        except (URLError, TimeoutError, ConnectionError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not download {url}. You can supply the ZIP with --archive.") from error


def prepare(destination, archive=None):
    config = json.loads(ASSET_CONFIG.read_text())
    marker = destination / ".archive-sha256"
    if archive is None and marker.is_file() and marker.read_text().strip() == config["sha256"]:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not marker.is_file():
        raise RuntimeError(f"Choose a new --data-dir. The existing directory is not a GWPF installation: {destination}")
    if marker.is_file() and marker.read_text().strip() != config["sha256"]:
        raise RuntimeError(f"Choose a new --data-dir for this dataset version: {destination}")

    with TemporaryDirectory(dir=destination.parent) as temporary:
        work = Path(temporary)
        if archive is None:
            print(f"Downloading {config['name']} ({config['bytes'] / 1024**2:.0f} MiB)", flush=True)
            archive = work / config["name"]
            download(config["url"], archive)
        if not archive.is_file():
            raise FileNotFoundError(f"GWPF archive does not exist: {archive}")
        if archive.stat().st_size != config["bytes"] or digest(archive) != config["sha256"]:
            raise ValueError(f"Archive size or SHA-256 differs from the GWPF release: {archive}")
        if marker.is_file():
            return destination

        unpacked = work / "extracted"
        unpacked.mkdir()
        with ZipFile(archive) as bundle:
            manifest = json.loads(bundle.read(MANIFEST))
            expected = manifest["files"]
            if set(bundle.namelist()) != {*expected, MANIFEST, "DATA_SOURCES.md"}:
                raise ValueError("Unexpected files in the aligned archive")
            for name in bundle.namelist():
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                    raise ValueError(f"Unsafe archive path: {name}")
                path = Path(bundle.extract(name, unpacked))
                if name in expected and digest(path) != expected[name]:
                    raise ValueError(f"File SHA-256 differs from the manifest: {name}")
        (unpacked / marker.name).write_text(config["sha256"] + "\n")
        try:
            unpacked.rename(destination)
        except OSError:
            if not marker.is_file() or marker.read_text().strip() != config["sha256"]:
                raise

    print(f"Verified data and reference weights in {destination}", flush=True)
    return destination
