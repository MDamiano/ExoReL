__version__ = '3.2.2'
__fmod_version__ = '3.3'
__network_version__ = '1.0'

import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from typing import Iterable


# PHOENIX atlas archive linked from STScI's reference-atlases page.
_STSYNPHOT_PHOENIX_URL = (
    "https://archive.stsci.edu/hlsps/reference-atlases/"
    "hlsp_reference-atlases_hst_multi_phoenix-models_multi_v3_synphot5.tar"
)


def _is_nonempty_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    for _root, _dirs, files in os.walk(path):
        if files:
            return True
    return False


def _phoenix_atlas_path(data_root: str) -> str:
    return os.path.join(data_root, "grid", "phoenix")


def _is_complete_phoenix_directory(phoenix_path: str) -> bool:
    if not os.path.isfile(os.path.join(phoenix_path, "catalog.fits")):
        return False
    for _root, _dirs, files in os.walk(phoenix_path):
        if any(
            filename != "catalog.fits"
            and filename.lower().endswith((".fits", ".fits.gz"))
            for filename in files
        ):
            return True
    return False


def _is_complete_phoenix_atlas(data_root: str) -> bool:
    return _is_complete_phoenix_directory(_phoenix_atlas_path(data_root))


def _set_stsynphot_data_root(data_root: str) -> str:
    data_root = os.path.abspath(os.path.expanduser(data_root))
    os.environ["PYSYN_CDBS"] = data_root

    # stsynphot reads PYSYN_CDBS when imported. Keep an already-imported module
    # synchronized as well (for notebooks that import stsynphot first).
    stsynphot_module = sys.modules.get("stsynphot")
    if stsynphot_module is not None and hasattr(stsynphot_module, "conf"):
        stsynphot_module.conf.rootdir = data_root
    return data_root


def _safe_extract_tar(archive_path: str, destination: str) -> None:
    destination = os.path.realpath(destination)
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            member_path = os.path.realpath(os.path.join(destination, member.name))
            if os.path.commonpath((destination, member_path)) != destination:
                raise RuntimeError(
                    f"Unsafe path in stsynphot PHOENIX archive: {member.name}"
                )
            if member.issym() or member.islnk():
                raise RuntimeError(
                    f"Unsupported link in stsynphot PHOENIX archive: {member.name}"
                )
        archive.extractall(destination)


def _find_extracted_phoenix(extraction_root: str) -> str:
    for root, _dirs, files in os.walk(extraction_root):
        if os.path.basename(root) == "phoenix" and "catalog.fits" in files:
            return root
    raise RuntimeError(
        "The downloaded archive does not contain a grid/phoenix/catalog.fits atlas."
    )


def setup_stsynphot_data(data_root=None, force: bool = False) -> str:
    """Download and configure the local stsynphot PHOENIX reference atlas.

    The one-time download is approximately 1.8 GB. By default the atlas is
    installed under ``ExoReL/stsynphot_data/grid/phoenix``. A complete existing
    installation is reused unless ``force=True`` is requested.
    """
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    if data_root is None:
        data_root = os.path.join(pkg_dir, "stsynphot_data")
    data_root = os.path.abspath(os.path.expanduser(os.fspath(data_root)))

    if _is_complete_phoenix_atlas(data_root) and not force:
        return _set_stsynphot_data_root(data_root)

    # Keep the large temporary archive inside the ignored data directory so an
    # interrupted setup never leaves a multi-gigabyte untracked repository file.
    os.makedirs(data_root, exist_ok=True)
    work_dir = tempfile.mkdtemp(prefix=".stsynphot-phoenix-", dir=data_root)
    archive_path = os.path.join(work_dir, "phoenix.tar")
    extraction_root = os.path.join(work_dir, "extracted")
    os.makedirs(extraction_root)
    staging_path = None

    try:
        print(
            "ExoReL: Downloading the stsynphot PHOENIX reference atlas "
            "(~1.8 GB) from STScI. This is a one-time setup...",
            flush=True,
        )

        last_reported = [-10]

        def _report_progress(block_count, block_size, total_size):
            if total_size <= 0:
                return
            percent = min(100, int(block_count * block_size * 100 / total_size))
            if percent >= last_reported[0] + 10:
                last_reported[0] = percent
                print(f"ExoReL: PHOENIX download {percent}%", flush=True)

        urllib.request.urlretrieve(
            _STSYNPHOT_PHOENIX_URL,
            archive_path,
            reporthook=_report_progress,
        )
        _safe_extract_tar(archive_path, extraction_root)
        extracted_phoenix = _find_extracted_phoenix(extraction_root)

        # Build and validate a staging atlas before replacing a partial/old one.
        grid_path = os.path.join(data_root, "grid")
        os.makedirs(grid_path, exist_ok=True)
        staging_path = tempfile.mkdtemp(prefix=".phoenix-", dir=grid_path)
        os.rmdir(staging_path)
        shutil.move(extracted_phoenix, staging_path)
        if not _is_complete_phoenix_directory(staging_path):
            raise RuntimeError("The extracted stsynphot PHOENIX atlas is incomplete.")

        phoenix_path = _phoenix_atlas_path(data_root)
        if os.path.exists(phoenix_path):
            shutil.rmtree(phoenix_path)
        os.replace(staging_path, phoenix_path)
    except Exception as exc:
        raise RuntimeError(
            "Failed to install the stsynphot PHOENIX atlas from STScI. "
            f"Retry the setup/download. Details: {exc}"
        ) from exc
    finally:
        if staging_path and os.path.isdir(staging_path):
            shutil.rmtree(staging_path, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    if not _is_complete_phoenix_atlas(data_root):
        raise RuntimeError("The installed stsynphot PHOENIX atlas is incomplete.")

    print(f"ExoReL: stsynphot PHOENIX atlas installed in {data_root}", flush=True)
    return _set_stsynphot_data_root(data_root)


def _ensure_stsynphot_data(pkg_dir: str) -> str:
    local_root = os.path.join(pkg_dir, "stsynphot_data")
    if _is_complete_phoenix_atlas(local_root):
        return _set_stsynphot_data_root(local_root)

    configured_root = os.environ.get("PYSYN_CDBS")
    if configured_root and _is_complete_phoenix_atlas(
        os.path.abspath(os.path.expanduser(configured_root))
    ):
        return _set_stsynphot_data_root(configured_root)

    return setup_stsynphot_data(local_root)

_DRIVE_FORWARD_MOD_ID = "1AhGDQ-BGrZICbq1050izD8gcvTje_Jz4"
_DRIVE_NETWORKS_ID = "1MQcQaVZpEeRwyYrl-cGY-cU6QX0wDH_2"


def _version_matches(marker_path: str, expected: str) -> bool:
    try:
        with open(marker_path, "r", encoding="utf-8") as marker:
            return marker.read().strip() == expected
    except OSError:
        return False


def _forward_model_member(path: str) -> bool:
    # The 3.3 archive also contains the retired solver and its example runs.
    _, _, relative = path.partition("/")
    return not (
        relative.endswith((".c", ".h", ".textClipping"))
        or relative.startswith("Result/")
        or relative == "Data/solar0.txt"
    )


def _download_drive_zip(file_id: str, name: str, destination: str) -> None:
    """Download a public Google Drive ZIP archive and extract it into ``destination``."""
    try:
        import gdown  # type: ignore
        import zipfile
    except Exception as e:  # pragma: no cover - import-time environment dependent
        raise RuntimeError(
            f"Required data folder '{name}' is missing or outdated. Please install "
            f"'gdown' (pip install gdown) and retry, or manually download '{name}' "
            "from the project's README link."
        ) from e

    # Download the archive to an explicit filename. Passing a directory directly
    # is ambiguous to gdown: versions that do not see a trailing separator can
    # treat the directory itself as the output filename and return it, causing
    # ZipFile to receive a directory path.
    # use_cookies=False avoids interactive confirmation for public files.
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=destination) as download_dir:
        archive_path = os.path.join(download_dir, f"{name}.zip")
        downloaded_zip = gdown.download(id=file_id, output=archive_path, use_cookies=False)
        if not downloaded_zip or not os.path.isfile(archive_path):
            raise RuntimeError(f"Download failed for {name} archive.")
        if not zipfile.is_zipfile(archive_path):
            raise RuntimeError(f"Downloaded {name} file is not a valid ZIP archive.")
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            members = None
            if name == "forward_mod":
                members = [m for m in zip_ref.infolist() if _forward_model_member(m.filename)]
            zip_ref.extractall(destination, members=members)
    shutil.rmtree(os.path.join(destination, "__MACOSX"), ignore_errors=True)


def setup_emulator_networks() -> None:
    """Install the optional networks on first use or before an offline job."""
    forward_mod_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "forward_mod")
    networks_path = os.path.join(forward_mod_path, "networks")
    marker = os.path.join(networks_path, "__network_version__")
    if _version_matches(marker, __network_version__):
        return

    from filelock import FileLock

    # Keep the lock outside the directory being replaced. Another rank may
    # finish installing the networks while this process waits.
    with FileLock(os.path.join(forward_mod_path, ".networks.lock")):
        if not _version_matches(marker, __network_version__):
            _install_emulator_networks(forward_mod_path, networks_path)


def _install_emulator_networks(forward_mod_path: str, networks_path: str) -> None:
    print(
        "ExoReL: Emulator networks are missing or outdated. Downloading from "
        "Google Drive (~820 MB)... This may take a few minutes.",
        flush=True,
    )
    # Extract into a staging directory so a failed download keeps the old networks.
    staging_root = tempfile.mkdtemp(prefix=".networks-", dir=forward_mod_path)
    try:
        _download_drive_zip(_DRIVE_NETWORKS_ID, "networks", staging_root)
        staged = os.path.join(staging_root, "networks")
        if not _version_matches(os.path.join(staged, "__network_version__"), __network_version__):
            raise RuntimeError(
                "The downloaded archive does not contain networks/__network_version__ "
                f"matching version {__network_version__}."
            )
        shutil.rmtree(networks_path, ignore_errors=True)
        os.replace(staged, networks_path)
    except Exception as e:  # pragma: no cover - network dependent
        raise RuntimeError(
            "Failed to download the emulator networks from Google Drive. "
            "Run ExoReL.setup_emulator_networks() on a connected host or copy "
            f"the complete networks directory (version {__network_version__}) "
            f"to {networks_path}. Details: {e}"
        ) from e
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
    print("Success: ExoReL emulator networks are ready!")


def _ensure_required_data():
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    required_dirs: Iterable[str] = ("forward_mod",)
    forward_mod_path = os.path.join(pkg_dir, "forward_mod")
    preserved_networks = None
    if os.path.isdir(forward_mod_path) and not _version_matches(
        os.path.join(forward_mod_path, "__fmod_version__"), __fmod_version__
    ):
        # The networks are versioned separately; keep them across a forward_mod update.
        networks_path = os.path.join(forward_mod_path, "networks")
        if os.path.isdir(networks_path):
            preserved_networks = tempfile.mkdtemp(prefix=".networks-keep-", dir=pkg_dir)
            os.replace(networks_path, os.path.join(preserved_networks, "networks"))
        shutil.rmtree(forward_mod_path, ignore_errors=True)

    missing = [d for d in required_dirs if not _is_nonempty_dir(os.path.join(pkg_dir, d))]
    if missing:
        try:
            # Inform the user that a download is starting.
            print(
                "ExoReL: Required data folders missing: "
                + ", ".join(missing)
                + ". Downloading from Google Drive... This may take a minute.",
                flush=True,
            )

            _download_drive_zip(_DRIVE_FORWARD_MOD_ID, "forward_mod", pkg_dir)

            if not os.path.isdir(forward_mod_path):
                with os.scandir(pkg_dir) as entries:
                    for entry in entries:
                        if not entry.is_dir() or not entry.name.startswith("forward_mod"):
                            continue
                        if entry.name != "forward_mod":
                            os.rename(entry.path, forward_mod_path)
                        break

        except Exception as e:  # pragma: no cover - network dependent
            raise RuntimeError(
                f"Failed to download required data folders from Google Drive: {e}"
            ) from e
        finally:
            if preserved_networks is not None:
                kept = os.path.join(preserved_networks, "networks")
                networks_path = os.path.join(forward_mod_path, "networks")
                if os.path.isdir(forward_mod_path) and not _version_matches(
                    os.path.join(networks_path, "__network_version__"), __network_version__
                ):
                    shutil.rmtree(networks_path, ignore_errors=True)
                    os.replace(kept, networks_path)
                shutil.rmtree(preserved_networks, ignore_errors=True)

    # Validate again after download
    still_missing = [d for d in required_dirs if not _is_nonempty_dir(os.path.join(pkg_dir, d))]
    if still_missing:
        raise RuntimeError(
            "Downloaded data appears incomplete. Missing: "
            + ", ".join(still_missing)
            + ". Please try again or download manually from the provided link in the README.md file."
        )
    elif missing:
        print("Success: ExoReL forward-model data are ready!")

    _ensure_stsynphot_data(pkg_dir)


_ensure_required_data()

from .__main__ import *
