# LRAC 2026 Submission Validator

This tool checks and packages a submission locally. It runs independently of
the data preparation pipeline and does not upload anything to Codabench.

Use the `edition/2026` branch and install
[uv](https://docs.astral.sh/uv/getting-started/installation/). Run these commands
from the repository root. The first run needs internet access for Python 3.11
or 3.12 and the validator dependencies. The `validator` extra does not install
the data preparation extra.

**Validate and package a submission directory:**

```text
uv run --locked --no-dev --extra validator lrac-validate submission --track track1 --output-zip track1_teamname.zip --report validation.json
```

**Check an existing submission ZIP:**

```text
uv run --locked --no-dev --extra validator lrac-validate track1_teamname.zip --track track1 --report validation.json
```

Use `track2` and `track2_teamname.zip` for Track 2. To check an extracted
submission without creating a ZIP, omit `--output-zip`. Checking a ZIP needs
temporary disk space for the extracted files.

Keep the output ZIP and JSON report beside the submission, not inside it.
Packaging copies the audio without conversion. It does not overwrite an
existing ZIP or create one when validation fails. The report can be replaced
on each run.

Include every required LRAC2 folder. You can add optional bitrate folders in
LRAC1 or LRAC2 independently, but each included folder must be complete.
For LRAC1, use the LRAC 1.0 Track 1 blind test set for either current track.
Copy the official `meta.csv` into every corresponding output folder you
include, for both LRAC1 and LRAC2. Use the files from the official download
without editing or resaving them. The validator checks their exact bytes.
It identifies WAVs by their full path within the submission, so the same
filename in different bitrate folders is allowed.

Exit codes: `0` valid, `1` invalid submission, `2` configuration or infrastructure
failure. Read `validation.json` for the full results. A pass checks the
submission format, not eligibility.

Without uv, install the project with `python -m pip install ".[validator]"`
and run `lrac-validate` with the same arguments.

## License

The validator code and documentation are licensed under the
[Apache License 2.0](../LICENSE). The validator does not contain any test
audio or source CSVs. Those files retain the licenses and attribution terms
of their official releases.
