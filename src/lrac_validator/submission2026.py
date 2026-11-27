# Copyright 2026 Cisco Systems, Inc. and its affiliates
# Apache-2.0

"""Check submission structure and media integrity without assessing codec quality."""

import argparse
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from openpyxl import load_workbook
from pypdf import PdfReader

from .contract2026 import (
    DOCUMENTS,
    SUBTYPES,
    digest,
    load_contract,
    optional_folder,
    relative_path,
    sha256_file,
    write_json,
)


class InvalidSubmission(ValueError):
    """Participant-controlled content failed validation."""


def audio_records(contract, track):
    return contract["tracks"][track] + contract.get("historical_tracks", {}).get(track, [])


def submission_records(root, contract, track):
    for record in audio_records(contract, track):
        folder = optional_folder(record)
        if folder is None or (root / folder).is_dir():
            yield record


def attribution_paths(contract, records):
    attribution = contract.get("attribution", {})
    paths = {}
    if not attribution:
        return paths
    for record in records:
        entry = attribution.get(record["source_path"].rpartition("/")[0])
        if entry is not None:
            folder = record["audio_path"].rpartition("/")[0]
            paths[f"{folder}/{entry['filename']}"] = entry["sha256"]
    return paths


def submission_files(root, contract, track):
    records = list(submission_records(root, contract, track))
    return sorted(
        (*DOCUMENTS, *(r["audio_path"] for r in records), *attribution_paths(contract, records))
    )


def check_members(names, directories, records, contract):
    selected = []
    optional = set()
    for record in records:
        folder = optional_folder(record)
        if folder is None or folder in directories:
            selected.append(record)
            if folder is not None:
                optional.add(folder)
    metadata = attribution_paths(contract, selected)
    expected = {*DOCUMENTS, *(record["audio_path"] for record in selected)}
    expected.update(metadata)
    if "LRAC1" in directories and not any(p.startswith("LRAC1/") for p in expected):
        raise InvalidSubmission("LRAC1/ has no output folders; omit it if unused")
    missing, extra = sorted(expected - names), sorted(names - expected)
    if not missing and not extra:
        return

    by_folder = {}
    for path in missing:
        folder, _, filename = path.rpartition("/")
        if folder in optional:
            by_folder.setdefault(folder, []).append(filename)
    errors = []
    for folder, filenames in by_folder.items():
        wav_count = sum(name.endswith(".wav") for name in filenames)
        items = [name for name in filenames if not name.endswith(".wav")]
        if wav_count:
            items.insert(0, f"{wav_count} WAV {'file' if wav_count == 1 else 'files'}")
        verb = "is" if len(filenames) == 1 else "are"
        errors.append(
            f"Optional folder {folder} is incomplete: {' and '.join(items)} {verb} missing. "
            "Either provide the complete folder or remove the folder entirely."
        )
    errors.extend(
        f"Missing official metadata: {path}. Copy {path.rpartition('/')[2]} "
        "from the corresponding official test-set folder without editing it."
        for path in missing
        if path in metadata
    )
    errors.extend(f"missing: {path}" for path in missing if path not in metadata)
    errors.extend(f"unexpected: {path}" for path in extra)
    raise InvalidSubmission("\n".join(errors))


def check_size(contract, key, size, label):
    limit = contract.get("limits", {}).get(key)
    if limit is not None and size > limit:
        raise InvalidSubmission(f"{label} exceeds the limit of {limit:,} bytes ({size:,} bytes).")


@contextmanager
def submission_root(path, contract, track):
    path = Path(path)
    records = audio_records(contract, track)
    allowed_dirs = {
        str(parent)
        for record in records
        for parent in relative_path(record["audio_path"]).parents
        if str(parent) != "."
    }
    try:
        if path.is_symlink():
            raise InvalidSubmission("Submission root cannot be a symlink")
        if path.is_dir():
            files, directories = set(), set()
            for item in path.rglob("*"):
                name = item.relative_to(path).as_posix()
                relative_path(name)
                if item.is_symlink() or not (item.is_dir() or item.is_file()):
                    raise InvalidSubmission(f"Symlink/special file: {name}")
                if item.is_dir():
                    if name not in allowed_dirs:
                        raise InvalidSubmission(f"Unexpected directory: {name}")
                    directories.add(name)
                else:
                    files.add(name)
            check_members(files, directories, records, contract)
            if "limits" in contract:
                check_size(
                    contract,
                    "unpacked_bytes",
                    sum((path / name).stat().st_size for name in files),
                    "Submission contents",
                )
            yield path
        else:
            check_size(contract, "zip_bytes", path.stat().st_size, "Submission ZIP")
            with (
                zipfile.ZipFile(path) as archive,
                tempfile.TemporaryDirectory(prefix="lrac_validate_") as temp,
            ):
                entries = archive.infolist()
                names, directories, seen = set(), set(), set()
                for entry in entries:
                    if entry.orig_filename != entry.filename:
                        raise InvalidSubmission(f"Unsafe archive path: {entry.orig_filename!r}")
                    name = entry.filename[:-1] if entry.is_dir() else entry.filename
                    member = relative_path(name)
                    if name in seen:
                        raise InvalidSubmission("Duplicate archive entries")
                    seen.add(name)
                    mode = stat.S_IFMT(entry.external_attr >> 16)
                    allowed_modes = (0, stat.S_IFDIR) if entry.is_dir() else (0, stat.S_IFREG)
                    if entry.flag_bits & 1 or mode not in allowed_modes:
                        raise InvalidSubmission(f"Encrypted or special archive entry: {name}")
                    if entry.is_dir():
                        if name not in allowed_dirs:
                            raise InvalidSubmission(f"Unexpected directory: {name}")
                        directories.add(name)
                    else:
                        names.add(name)
                        directories.update(str(p) for p in member.parents)
                check_members(names, directories, records, contract)
                check_size(
                    contract,
                    "unpacked_bytes",
                    sum(entry.file_size for entry in entries if not entry.is_dir()),
                    "Unpacked submission",
                )
                root = Path(temp)
                for entry in entries:
                    if not entry.is_dir():
                        target = root / entry.filename
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with (
                            archive.open(entry) as source,
                            target.open("xb") as destination,
                        ):
                            shutil.copyfileobj(source, destination, length=1024 * 1024)
                yield root
    except (
        zipfile.BadZipFile,
        NotImplementedError,
        RuntimeError,
        ValueError,
        zlib.error,
        EOFError,
    ) as error:
        if isinstance(error, InvalidSubmission):
            raise
        raise InvalidSubmission(str(error)) from error


def validate_directory(root, contract, track):
    """Check declared audio properties and decodability, not waveform similarity."""
    errors = []
    records = list(submission_records(root, contract, track))
    for name, expected in attribution_paths(contract, records).items():
        if sha256_file(root / name) != expected:
            errors.append(f"{name}: copy the original release CSV without changes")
    for record in records:
        name = record["audio_path"]
        try:
            with sf.SoundFile(root / name) as audio:
                actual = (audio.samplerate, audio.channels, audio.frames)
                expected = (
                    record["sample_rate_hz"],
                    record["channels"],
                    record["num_frames"],
                )
                if (
                    actual != expected
                    or audio.format not in ("WAV", "WAVEX")
                    or audio.subtype not in SUBTYPES
                ):
                    raise ValueError(
                        f"expected WAV 24 kHz mono, {expected[2]} frames, {SUBTYPES}; "
                        f"got {actual}, {audio.format}/{audio.subtype}"
                    )
                count = 0
                floating = audio.subtype == "FLOAT"
                for block in audio.blocks(
                    blocksize=65536,
                    dtype="float32" if floating else "int32",
                    always_2d=True,
                ):
                    if floating and not np.isfinite(block).all():
                        raise ValueError("non-finite samples")
                    count += len(block)
                if count != audio.frames:
                    raise ValueError("truncated audio")
        except (ValueError, RuntimeError, sf.LibsndfileError) as error:
            errors.append(f"{name}: {error}")
    try:
        pdf = PdfReader(root / DOCUMENTS[0])
        if pdf.is_encrypted or len(pdf.pages) == 0:
            raise ValueError("encrypted or empty PDF")
        for page in pdf.pages:
            if page.get_contents() is not None:
                page.get_contents().get_data()
    except Exception as error:
        # PDF parsers expose several format-specific exceptions.
        if isinstance(error, OSError):
            raise
        errors.append(f"{DOCUMENTS[0]}: {error}")
    try:
        workbook = load_workbook(root / DOCUMENTS[1], read_only=True, data_only=False)
        try:
            if not workbook.sheetnames:
                raise ValueError("empty workbook")
            for sheet in workbook:
                for _ in sheet.iter_rows(values_only=True):
                    pass
        finally:
            workbook.close()
    except Exception as error:
        if isinstance(error, OSError):
            raise
        errors.append(f"{DOCUMENTS[1]}: {error}")
    return {
        "valid": not errors,
        "track": track,
        "contract_digest": digest(contract),
        "preliminary": not contract["frozen"],
        "errors": errors,
    }


def validate(path, contract, track):
    try:
        with submission_root(path, contract, track) as root:
            return validate_directory(root, contract, track)
    except InvalidSubmission as error:
        return {
            "valid": False,
            "track": track,
            "contract_digest": digest(contract),
            "preliminary": not contract["frozen"],
            "errors": str(error).splitlines(),
        }


def package(directory, output, contract, track):
    directory, output = Path(directory), Path(output)
    if not directory.is_dir():
        raise ValueError("Packaging requires a submission directory")
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Output ZIP must be outside the submission directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    report = validate(directory, contract, track)
    if not report["valid"]:
        return report
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as f:
        temporary = Path(f.name)
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
        ) as archive:
            for name in submission_files(directory, contract, track):
                archive.write(directory / name, arcname=name)
        try:
            check_size(contract, "zip_bytes", temporary.stat().st_size, "Generated ZIP")
        except InvalidSubmission as error:
            return {**report, "valid": False, "errors": [str(error)]}
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {**report, "archive": str(output.resolve())}


def main(*, contract_path=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    if contract_path is None:
        parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--track", choices=("track1", "track2"), required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--output-zip", type=Path, help="Validate a directory and package it as a ZIP"
    )
    args = parser.parse_args()
    if contract_path is None:
        contract_path = args.contract
    if args.report:
        report_path = args.report.resolve()
        submission_path = args.submission.resolve()
        if report_path == contract_path.resolve():
            parser.error("--report must not overwrite the validator contract")
        if report_path.is_relative_to(
            submission_path
        ) or args.report.parent.resolve().is_relative_to(submission_path):
            parser.error("--report must be outside the input submission")
        if args.output_zip and report_path == args.output_zip.resolve():
            parser.error("--report and --output-zip must use different paths")
    try:
        contract = load_contract(contract_path)
        report = (
            package(args.submission, args.output_zip, contract, args.track)
            if args.output_zip
            else validate(args.submission, contract, args.track)
        )
        code = 0 if report["valid"] else 1
    except (OSError, ValueError, KeyError, TypeError) as error:
        report, code = (
            {"valid": False, "errors": [f"Infrastructure/configuration: {error}"]},
            2,
        )
    if not args.report:
        print(json.dumps(report, indent=2))
        return code
    try:
        write_json(args.report, report)
    except OSError as error:
        print(f"Cannot write validation report: {error}", file=sys.stderr)
        return 2
    if code == 0:
        print("Submission is valid.")
        if "archive" in report:
            print(f"Created ZIP: {report['archive']}")
    else:
        errors = report["errors"]
        verdict = "Submission is invalid" if code == 1 else "Validation could not run"
        print(f"{verdict}. Errors: {len(errors)}.")
        for error in errors[:5]:
            print(f"  {error}")
    print(f"Validation report: {args.report}")
    return code


if __name__ == "__main__":
    sys.exit(main())
