# Copyright 2026 Cisco Systems, Inc. and its affiliates
# Apache-2.0

"""Load and check the bundled LRAC 2026 submission contract."""

import hashlib
import json
import os
import tempfile
from itertools import pairwise
from pathlib import Path, PurePosixPath

TRACKS = ("track1", "track2")
DOCUMENTS = ("technical_report.pdf", "design_spreadsheet.xlsx")
SUBTYPES = ("PCM_16", "PCM_24", "PCM_32", "FLOAT")
BATTERY = {
    ("clean", "eng"): (1, 6, 12, 24, 32),
    ("clean", "spa"): (12, 32),
    ("clean", "cmn"): (12, 32),
    ("realworld", "eng"): (1, 6, 12, 24, 32),
    ("simultaneous-talkers", "eng"): (12, 32),
    ("drt", "eng"): (1,),
    ("drt", "spa"): (1,),
    ("drt", "cmn"): (1,),
    ("drt-tone", "cmn"): (1,),
}
LRAC2_CAPS = tuple(sorted(set().union(*BATTERY.values())))


def allowed_caps(pair):
    if pair not in BATTERY:
        raise ValueError(f"Unknown condition/language: {pair}")
    return LRAC2_CAPS


def relative_path(value):
    path = PurePosixPath(value)
    if (
        not value
        or not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or any(p in (".", "..") or ":" in p for p in path.parts)
        or "\\" in value
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(f"Unsafe relative path: {value!r}")
    return path


def source_folder(condition, language):
    if condition == "drt-tone":
        return f"drt_{language}_tone"
    return f"{condition.replace('-', '_')}_{language}"


def submission_path(source, condition, language, cap):
    folder = source_folder(condition, language)
    source = relative_path(source)
    if source.parent != PurePosixPath(folder):
        raise ValueError(f"Expected a file directly inside {folder}: {source}")
    return f"LRAC2/{folder}_{cap}kbps/{source.name}"


def optional_folder(record):
    path = PurePosixPath(record["audio_path"])
    if (
        path.parts[0] == "LRAC1"
        or record["cap_kbps"] not in BATTERY[record["condition"], record["language"]]
    ):
        return path.parent.as_posix()
    return None


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_contract(contract):
    if (
        set(contract)
        - {"release", "frozen", "tracks", "historical_tracks", "attribution", "limits"}
        or contract.get("release") != "LRAC-2026"
        or type(contract.get("frozen")) is not bool
        or set(contract.get("tracks", {})) != set(TRACKS)
    ):
        raise ValueError("Expected an LRAC-2026 contract with frozen flag and both tracks")
    if "attribution" in contract:
        groups = {source_folder(*pair) for pair in BATTERY}
        groups.update(
            record["source_path"].rpartition("/")[0]
            for records in contract.get("historical_tracks", {}).values()
            for record in records
        )
        attribution = contract["attribution"]
        if not isinstance(attribution, dict) or attribution.keys() - groups:
            raise ValueError("Unknown attribution source folder")
        for folder, entry in attribution.items():
            if (
                not isinstance(entry, dict)
                or set(entry) != {"filename", "sha256"}
                or not isinstance(entry["filename"], str)
                or len(relative_path(entry["filename"]).parts) != 1
                or not entry["filename"].endswith(".csv")
                or not isinstance(entry["sha256"], str)
                or len(entry["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in entry["sha256"])
            ):
                raise ValueError(f"Invalid attribution entry for {folder}")
    if "limits" in contract:
        limits = contract["limits"]
        if (
            not isinstance(limits, dict)
            or set(limits) != {"zip_bytes", "unpacked_bytes"}
            or any(type(size) is not int or size <= 0 for size in limits.values())
        ):
            raise ValueError("ZIP and unpacked size limits must be positive byte counts")
    fields = {
        "audio_path",
        "source_path",
        "condition",
        "language",
        "cap_kbps",
        "sample_rate_hz",
        "channels",
        "num_frames",
    }
    historical_tracks = contract.get("historical_tracks", {})
    if "historical_tracks" in contract and (
        set(historical_tracks) != set(TRACKS)
        or historical_tracks["track1"] != historical_tracks["track2"]
    ):
        raise ValueError("Both tracks must use the same LRAC1 Track 1 inventory")
    collections = [(track, records, False) for track, records in contract["tracks"].items()]
    collections += [(track, records, True) for track, records in historical_tracks.items()]
    for track, records, historical in collections:
        seen = set(DOCUMENTS)
        if not records:
            raise ValueError(f"Empty contract for {track}")
        for record in records:
            if set(record) != fields:
                raise ValueError(f"Unexpected record fields in {track}: {record}")
            path = str(relative_path(record["audio_path"]))
            relative_path(record["source_path"])
            if path in seen or not path.endswith(".wav"):
                raise ValueError(f"Duplicate/non-WAV contract path: {path}")
            seen.add(path)
            pair = (record["condition"], record["language"])
            if historical:
                if (
                    not path.startswith("LRAC1/")
                    or len(PurePosixPath(path).parts) != 3
                    or record["source_path"].startswith("track_2/")
                    or not record["condition"]
                    or not record["language"]
                    or type(record["cap_kbps"]) is not int
                    or record["cap_kbps"] <= 0
                ):
                    raise ValueError(f"Invalid historical record: {record}")
            elif (
                pair not in BATTERY
                or type(record["cap_kbps"]) is not int
                or record["cap_kbps"] not in allowed_caps(pair)
            ):
                raise ValueError(f"Unsupported condition/language/cap: {record}")
            if not historical and path != submission_path(
                record["source_path"], *pair, record["cap_kbps"]
            ):
                raise ValueError(f"Submission path does not match source/cap: {path}")
            if (
                record["sample_rate_hz"] != 24000
                or record["channels"] != 1
                or type(record["num_frames"]) is not int
                or record["num_frames"] <= 0
            ):
                raise ValueError(f"Invalid audio properties: {path}")
        for a, b in pairwise(sorted(seen)):
            if b.startswith(a + "/"):
                raise ValueError(f"File/directory collision: {a}")
        sources = {}
        caps_by_pair = {}
        for record in records:
            key = (record["condition"], record["language"], record["source_path"])
            sources.setdefault(key, []).append(record)
            caps_by_pair.setdefault(key[:2], set()).add(record["cap_kbps"])
        for key, members in sources.items():
            caps = {m["cap_kbps"] for m in members}
            if (
                (not historical and caps != caps_by_pair[key[:2]].union(BATTERY[key[:2]]))
                or len(caps) != len(members)
                or len({m["num_frames"] for m in members}) != 1
            ):
                raise ValueError(f"Incomplete caps or inconsistent frames: {key}")
        if not historical and contract["frozen"] and {key[:2] for key in sources} != set(BATTERY):
            raise ValueError(f"Frozen {track} must cover the full evaluation battery")
    return contract


def load_contract(path):
    return validate_contract(json.loads(Path(path).read_text()))
