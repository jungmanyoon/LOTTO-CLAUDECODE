"""Label-blind, compact storage for fixed-budget random reference tickets.

Every replicate contains distinct six-number combinations. Replicates, rounds,
and arms are independent samples and may share combinations. The caller owns
the population's uniqueness; sampled duplicate combinations cause an error.
"""

import hashlib
import math
from numbers import Integral
import os
from pathlib import Path, PureWindowsPath
import tempfile
import zipfile

import numpy as np


ARMS = ("same_pool_uniform_replicates", "whole_space_uniform_replicates")
TOTAL_COMBINATIONS = math.comb(45, 6)
MAX_ARRAY_BYTES = 256 * 1024 * 1024


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _dimensions(tickets, repetitions):
    tickets = _integer(tickets, "tickets")
    repetitions = _integer(repetitions, "repetitions")
    if tickets > TOTAL_COMBINATIONS:
        raise ValueError("Ticket budget exceeds the distinct six-number universe")
    if tickets * repetitions * 6 * len(ARMS) > MAX_ARRAY_BYTES:
        raise ValueError("Baseline arrays exceed the 256 MiB memory budget; no partial sample will be returned")
    return tickets, repetitions


def _derived_seed(seed, round_num, arm):
    return int.from_bytes(hashlib.sha256(f"{seed}:{round_num}:{arm}".encode()).digest()[:8], "big")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_batch(batch, tickets):
    array = np.asarray(batch)
    if array.shape != (tickets, 6) or not np.issubdtype(array.dtype, np.integer) or np.any((array < 1) | (array > 45)):
        raise ValueError("A baseline batch must contain six integer numbers in 1..45 per ticket")
    canonical = np.ascontiguousarray(np.sort(array, axis=1), dtype=np.uint8)
    if np.any(np.diff(canonical, axis=1) == 0):
        raise ValueError("A baseline ticket contains repeated numbers")
    keys = canonical.view(np.dtype((np.void, 6))).ravel()
    if len(np.unique(keys)) != tickets:
        raise ValueError("A baseline batch contains duplicate combinations")
    return canonical


def _whole_space_batch(rng, tickets):
    """Uniform iid six-number sets, rejecting duplicates in first-seen order."""
    accepted = np.empty((tickets, 6), dtype=np.uint8)
    count = 0
    while count < tickets:
        proposed = np.sort(
            np.argpartition(rng.random((min(tickets - count, 1000), 45)), 5, axis=1)[:, :6] + 1,
            axis=1,
        ).astype(np.uint8)
        combined = np.concatenate((accepted[:count], proposed))
        keys = combined.view(np.dtype((np.void, 6))).ravel()
        _, first = np.unique(keys, return_index=True)
        ordered = np.sort(first)
        count = len(ordered)
        accepted[:count] = combined[ordered]
    return accepted


def _safe_path(root, relative_path):
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("Baseline artifact path must be a nonempty relative path")
    relative = Path(relative_path)
    if relative.is_absolute() or PureWindowsPath(relative_path).drive or ".." in relative.parts:
        raise ValueError("Baseline artifact path must stay within the replay directory")
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Baseline artifact path escapes the replay directory") from exc
    return path


def write_baseline_artifact(output_dir, round_num, pool, tickets, repetitions, seed):
    """Generate both arms without labels and publish one immutable atomic NPZ.

    Result arrays consume 12 MB (decimal) for 1,000 repeats of 1,000 tickets;
    bounded per-batch validation/compression allocations are additional. The
    existing pool is sampled without copying or sorting its entire population.
    """
    round_num = _integer(round_num, "round_num")
    seed = _integer(seed, "seed", minimum=0)
    tickets, repetitions = _dimensions(tickets, repetitions)
    pool = np.asarray(pool)
    if pool.ndim != 2 or pool.shape[1] != 6 or not np.issubdtype(pool.dtype, np.integer):
        raise ValueError("Pool must be an integer array with six numbers per combination")
    if len(pool) < tickets:
        raise ValueError("Pool cannot supply the distinct ticket budget")

    arrays = {}
    for arm in ARMS:
        rng = np.random.default_rng(_derived_seed(seed, round_num, arm))
        batches = np.empty((repetitions, tickets, 6), dtype=np.uint8)
        for repeat in range(repetitions):
            batches[repeat] = (
                _canonical_batch(pool[rng.choice(len(pool), tickets, replace=False)], tickets)
                if arm == ARMS[0]
                else _whole_space_batch(rng, tickets)
            )
        arrays[arm] = batches

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = _safe_path(root, "baselines")
    folder.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=f"{round_num}.", suffix=".tmp", dir=folder, delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        checksum = _digest(temporary)
        destination = _safe_path(root, f"baselines/{round_num}_{checksum}.npz")
        # Atomic no-clobber publication: a retry can reuse the same immutable
        # artifact, but a pre-existing file is never overwritten.
        try:
            if os.name == "nt":
                # Windows rename is atomic within this directory and refuses
                # existing targets, including on volumes that deny hard links.
                os.rename(temporary, destination)
                temporary = None
            else:
                # POSIX rename would replace a concurrent writer's artifact.
                os.link(temporary, destination)
        except FileExistsError:
            if not destination.is_file() or _digest(destination) != checksum:
                raise ValueError("Existing baseline artifact has inconsistent contents") from None
        return {
            "schema_version": 1,
            "relative_path": destination.relative_to(root).as_posix(),
            "sha256": checksum,
            "repetitions": repetitions,
            "tickets": tickets,
            "size_bytes": destination.stat().st_size,
        }
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_baseline_artifact(output_dir, metadata):
    """Verify the frozen file and every replicate before releasing any arrays."""
    if not isinstance(metadata, dict) or type(metadata.get("schema_version")) is not int:
        raise ValueError("Invalid baseline artifact metadata")
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported baseline artifact schema")
    tickets, repetitions = _dimensions(metadata.get("tickets"), metadata.get("repetitions"))
    checksum = metadata.get("sha256")
    if not isinstance(checksum, str) or len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
        raise ValueError("Invalid baseline artifact digest")
    size = _integer(metadata.get("size_bytes"), "size_bytes")
    root = Path(output_dir).resolve()
    path = _safe_path(root, metadata.get("relative_path"))
    if path.suffix != ".npz" or not path.is_file():
        raise ValueError("Baseline artifact must name an existing NPZ file")
    if path.stat().st_size != size or _digest(path) != checksum:
        raise ValueError("Baseline artifact does not match its frozen size and digest")
    with zipfile.ZipFile(path) as compressed:
        entries = compressed.infolist()
        expected_names = {f"{arm}.npy" for arm in ARMS}
        if len(entries) != len(ARMS) or {entry.filename for entry in entries} != expected_names:
            raise ValueError("Baseline artifact must contain exactly the two reference arrays")
        expected_bytes = repetitions * tickets * 6
        if any(entry.file_size > expected_bytes + 10000 for entry in entries):
            raise ValueError("Baseline artifact expands beyond its declared dimensions")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(ARMS) or len(archive.files) != len(ARMS):
            raise ValueError("Baseline artifact must contain exactly the two reference arms")
        arrays = {}
        for arm in ARMS:
            array = np.asarray(archive[arm])
            if array.dtype != np.dtype(np.uint8) or array.shape != (repetitions, tickets, 6):
                raise ValueError("Baseline artifact array shape or dtype is inconsistent")
            for batch in array:
                _canonical_batch(batch, tickets)
            arrays[arm] = array
    return arrays
