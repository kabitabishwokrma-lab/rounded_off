"""Small, model-free helpers for validated assets and private study persistence."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import random
import re
import secrets
import tempfile
from datetime import datetime, timezone
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESPONSE_COLUMNS = "participant_code,consent,submitted_at_utc,pair_id,instrument,a_clip_id,b_clip_id,a_rating,b_rating,preference,familiarity,comment".split(
    ","
)
PAIR_COLUMNS = "pair_id,instrument,baseline_clip_id,adapted_clip_id,baseline_path,adapted_path,prompt_id,seed,selection_seed".split(
    ","
)

# Validate file paths to prevent directory traversal and ensure cross-platform compatibility.
def safe_path(root, relative, must_exist=False):
    from pathlib import PureWindowsPath

    raw = str(relative).replace("\\", "/")
    windows = PureWindowsPath(str(relative))
    rel = Path(raw)
    if (
        not raw.strip()
        or windows.drive
        or windows.root
        or rel.is_absolute()
        or ".." in rel.parts
    ):
        raise ValueError(
            "Expected a repository-relative path; drive letters, UNC paths and traversal are forbidden"
        )
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *[f"COM{i}" for i in range(1, 10)],
        *[f"LPT{i}" for i in range(1, 10)],
    }
    for part in rel.parts:
        if (
            any(c in part for c in '<>:"|?*')
            or part.endswith((" ", "."))
            or part.split(".")[0].upper() in reserved
        ):
            raise ValueError("Path is not portable between Windows and macOS")
    root = Path(root).resolve()
    p = (root / rel).resolve()
    if not p.is_relative_to(root):
        raise ValueError("Path escapes repository")
    if must_exist and not p.is_file():
        raise FileNotFoundError("Asset is unavailable: " + raw)
    return p

# Generate a SHA-256 checksum to verify file integrity.
def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def configs(root=ROOT):
    import yaml

    e, m, p = [
        yaml.safe_load((Path(root) / "config" / name).read_text(encoding="utf-8"))
        for name in ["experiment.yaml", "models.yaml", "prompts.yaml"]
    ]
    for rel in e["paths"].values():
        safe_path(root, rel)
    return e, m, p


def table(path, required=()):
    if not Path(path).is_file():
        return pd.DataFrame(columns=list(required))
    try:
        df = pd.read_csv(
            path,
            keep_default_na=False,
            dtype={
                k: str
                for k in [
                    "clip_id",
                    "source_id",
                    "source_group",
                    "instrument",
                    "relative_path",
                    "sha256",
                    "model_revision",
                    "config_hash",
                    "adapter_hash",
                    "baseline_clip_id",
                    "adapted_clip_id",
                    "participant_code",
                    "pair_id",
                ]
            },
        )
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=list(required))
    if set(required) - set(df):
        raise ValueError("Invalid table schema: " + Path(path).name)
    return df


def public_mode():
    return os.environ.get("ROUNDED_OFF_PUBLIC", "0") == "1"


def sources(root, exp):
    frame = table(
        safe_path(root, exp["paths"]["metadata"]) / "sources.csv",
        ["filename", "source_url"],
    )
    frame["source_id"] = frame.filename.map(
        lambda name: (
            Path(name.replace("\\", "/")).parent.name
            + "_"
            + Path(name.replace("\\", "/")).stem
        )
    )
    frame["source_interval"] = frame.get("split", "")
    frame["split"] = frame.get("dataset_split", "")
    if "allowed_use" not in frame:
        frame["allowed_use"] = ""
    return frame


def can_play(root, exp, row, public=False):
    """References need explicit playback rights; adapted public audio needs all training rights."""
    if row.get("condition") == "reference":
        s = sources(root, exp)
        s = s[s.source_id == row.get("source_id")]
        if len(s) != 1:
            return False
        permissions = set(s.iloc[0].allowed_use.split(";"))
        return "public_playback" in permissions or (
            not public and "private_playback" in permissions
        )
    if row.get("condition") == "adapted" and public:
        s = sources(root, exp)
        s = s[s.split == "train"]
        return (
            not s.empty
            and s.allowed_use.map(lambda x: "public_playback" in x.split(";")).all()
        )
    return row.get("condition") in {"baseline", "adapted"}

# Collect and validate available audio files before allowing playback.
def assets(root, exp, public=False):
    rows = []
    warnings = []
    for condition in ["baseline", "adapted"]:
        path = (
            safe_path(root, exp["paths"]["outputs"]) / condition / "generation_log.csv"
        )
        df = table(
            path,
            ["clip_id", "instrument", "prompt_id", "relative_path", "status", "sha256"],
        )
        for row in df[df.status == "ok"].to_dict("records"):
            row["condition"] = condition
            try:
                p = safe_path(root, row["relative_path"], True)
                if p.suffix.lower() != ".wav" or not p.is_relative_to(
                    safe_path(root, exp["paths"]["outputs"]) / condition
                ):
                    raise ValueError("Invalid audio location")
                if sha256(p) != row["sha256"]:
                    raise ValueError("Audio integrity mismatch")
                if can_play(root, exp, row, public):
                    rows.append(row)
            except (ValueError, FileNotFoundError):
                warnings.append("Unavailable or invalid asset: " + str(row["clip_id"]))
    df = table(
        safe_path(root, exp["paths"]["metadata"]) / "evaluation.csv",
        ["clip_id", "source_id", "instrument", "relative_path", "sha256", "split"],
    )
    for row in df[df.split == "evaluation"].to_dict("records"):
        row.update(condition="reference", prompt_id="reference")
        try:
            p = safe_path(root, row["relative_path"], True)
            if (
                not p.is_relative_to(
                    safe_path(root, exp["paths"]["processed"]) / "evaluation"
                )
                or sha256(p) != row["sha256"]
            ):
                raise ValueError("Reference integrity mismatch")
            if can_play(root, exp, row, public):
                rows.append(row)
        except (ValueError, FileNotFoundError):
            warnings.append("Unavailable reference: " + str(row["clip_id"]))
    return pd.DataFrame(
        rows,
        columns=sorted(
            set(
                ["clip_id", "condition", "instrument", "prompt_id", "relative_path"]
                + list({k for r in rows for k in r})
            )
        ),
    ), warnings


# Ensure listening study pairs are unique and balanced across instruments.
def validate_pairs(pairs):
    if set(PAIR_COLUMNS) - set(pairs) or pairs.empty:
        raise ValueError("No study pairs available; run notebook 07")
    if (
        pairs.pair_id.duplicated().any()
        or pairs.baseline_clip_id.duplicated().any()
        or pairs.adapted_clip_id.duplicated().any()
    ):
        raise ValueError("Duplicate study pair assets")
    if (
        len(pairs) not in (6, 9)
        or pairs.instrument.nunique() != 3
        or pairs.groupby("instrument").size().nunique() != 1
    ):
        raise ValueError("Study must contain six or nine balanced pairs")
    if (pairs.groupby("instrument").prompt_id.nunique() != 2).any():
        raise ValueError("Both prompt conditions must be represented per instrument")
    return pairs


def new_participant_code():
    return secrets.token_hex(6).upper()


def valid_code(code):
    return bool(re.fullmatch(r"[0-9A-F]{12}", str(code)))


def study_hash(pairs):
    return hashlib.sha256(
        pairs[PAIR_COLUMNS].sort_values("pair_id").to_json(orient="records").encode()
    ).hexdigest()


def atomic_create(path, payload):
    """Portable single-writer lock plus atomic replacement; never overwrite a record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Record already exists")
    lock = path.with_name(path.name + ".lock")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise OSError(
            "Record is being written; retry shortly. A lock from a crashed process needs private researcher inspection."
        ) from exc
    tmp = None
    try:
        if path.exists():
            raise FileExistsError("Record already exists")
        fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
        lock.rmdir()

# Randomise audio presentation order while maintaining consistent participant assignments.
def assignment(root, exp, pairs, code):
    if not valid_code(code):
        raise ValueError("Use your 12-character study code")
    validate_pairs(pairs)
    fingerprint = study_hash(pairs)
    folder = safe_path(root, Path(exp["paths"]["listening"]) / "responses")
    path = safe_path(
        root,
        Path(exp["paths"]["listening"]) / "responses/.assignments" / (code + ".json"),
    )
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["study_hash"] != fingerprint:
            raise ValueError(
                "Study changed; preserve prior collection and use a new study directory"
            )
        validate_assignment(result, pairs)
        return result
    rng = random.Random(
        int(hashlib.sha256((code + fingerprint).encode()).hexdigest(), 16)
    )
    records = pairs.to_dict("records")
    rng.shuffle(records)
    items = []
    for r in records:
        baseline_first = bool(rng.getrandbits(1))
        items.append(
            {
                "pair_id": r["pair_id"],
                "instrument": r["instrument"],
                "a_clip_id": r["baseline_clip_id"]
                if baseline_first
                else r["adapted_clip_id"],
                "b_clip_id": r["adapted_clip_id"]
                if baseline_first
                else r["baseline_clip_id"],
                "a_path": r["baseline_path"] if baseline_first else r["adapted_path"],
                "b_path": r["adapted_path"] if baseline_first else r["baseline_path"],
            }
        )
    result = {"participant_code": code, "study_hash": fingerprint, "pairs": items}
    try:
        atomic_create(path, result)
    except FileExistsError:
        return assignment(root, exp, pairs, code)
    return result


def validate_assignment(mapping, pairs):
    if not valid_code(mapping.get("participant_code", "")) or mapping.get(
        "study_hash"
    ) != study_hash(pairs):
        raise ValueError("Invalid private assignment")
    entries = mapping.get("pairs", [])
    if len(entries) != len(pairs) or {e["pair_id"] for e in entries} != set(
        pairs.pair_id
    ):
        raise ValueError("Incomplete assignment")
    for e in entries:
        p = pairs[pairs.pair_id == e["pair_id"]].iloc[0]
        expected = {
            p.baseline_clip_id: p.baseline_path,
            p.adapted_clip_id: p.adapted_path,
        }
        if e["instrument"] != p.instrument or {e["a_clip_id"], e["b_clip_id"]} != set(
            expected
        ):
            raise ValueError("Assignment clip mismatch")
        if (
            e["a_path"] != expected[e["a_clip_id"]]
            or e["b_path"] != expected[e["b_clip_id"]]
        ):
            raise ValueError("Assignment path mismatch")

# Validate participant consent, ratings and responses before saving.
def validate_response(row, mapping):
    if set(RESPONSE_COLUMNS) - set(row):
        raise ValueError("Incomplete response")
    if row["consent"] is not True:
        raise ValueError("Consent required")
    if (
        not valid_code(row["participant_code"])
        or row["participant_code"] != mapping["participant_code"]
    ):
        raise ValueError("Invalid participant code")
    entries = [e for e in mapping["pairs"] if e["pair_id"] == row["pair_id"]]
    if len(entries) != 1:
        raise ValueError("Unknown pair")
    if any(row[k] != entries[0][k] for k in ["instrument", "a_clip_id", "b_clip_id"]):
        raise ValueError("Response/assignment mismatch")
    if any(
        type(row[k]) is not int or not 1 <= row[k] <= 5
        for k in ["a_rating", "b_rating"]
    ):
        raise ValueError("Ratings must be integers 1–5")
    if type(row["familiarity"]) is not int or not 1 <= row["familiarity"] <= 5:
        raise ValueError("Familiarity must be 1–5")
    if row["preference"] not in ["A", "B", "unsure"]:
        raise ValueError("Invalid preference")
    if not isinstance(row["comment"], str) or len(row["comment"]) > 1000:
        raise ValueError("Comment too long")
    submitted = datetime.fromisoformat(row["submitted_at_utc"])
    if submitted.tzinfo is None or submitted.utcoffset().total_seconds() != 0:
        raise ValueError("Timestamp must be UTC")
    return row


def submit_response(root, exp, row, mapping):
    validate_response(row, mapping)
    if not re.fullmatch(r"pair_[0-9]{2}", row["pair_id"]):
        raise ValueError("Invalid pair ID")
    path = safe_path(
        root,
        Path(exp["paths"]["listening"])
        / "responses"
        / (row["participant_code"] + "_" + row["pair_id"] + ".json"),
    )
    atomic_create(path, {k: row[k] for k in RESPONSE_COLUMNS})
    return path

# Load validated participant responses and detect duplicate or invalid records.
def read_responses(root, exp, pairs):
    folder = safe_path(root, Path(exp["paths"]["listening"]) / "responses")
    rows = []
    errors = []
    seen = set()
    for path in sorted(folder.glob("*.json")):
        try:
            path = safe_path(root, path.relative_to(Path(root).resolve()), True)
            r = json.loads(path.read_text(encoding="utf-8"))
            code = r.get("participant_code", "")
            if not valid_code(code):
                raise ValueError("Invalid code")
            mapping_path = safe_path(
                root,
                Path(exp["paths"]["listening"])
                / "responses/.assignments"
                / (code + ".json"),
                True,
            )
            m = json.loads(mapping_path.read_text(encoding="utf-8"))
            validate_assignment(m, pairs)
            validate_response(r, m)
            key = (code, r["pair_id"])
            if key in seen:
                raise ValueError("Duplicate participant/pair response")
            seen.add(key)
            rows.append(r)
        except (ValueError, KeyError, FileNotFoundError, TypeError):
            errors.append(path.name)
    if errors:
        raise ValueError(
            f"{len(errors)} invalid/duplicate response files; inspect privately before analysis"
        )
    return pd.DataFrame(rows, columns=RESPONSE_COLUMNS)
