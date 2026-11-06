"""Read speaker metadata and WAV headers for the descriptive statistics notebook."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import wave


SPLITS = {
    "test": "noisy_testset_wav",
    "train_56": "noisy_trainset_56spk_wav",
    "train_28": "noisy_trainset_28spk_wav",
}


def read_speakers(path):
    speakers = {}
    with path.open(encoding="utf-8") as source:
        header = next(source).split()
        if header != ["ID", "AGE", "GENDER", "ACCENTS", "REGION"]:
            raise ValueError(f"Unexpected speaker metadata header: {header}")
        for line_number, line in enumerate(source, start=2):
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 4:
                raise ValueError(f"Invalid metadata at line {line_number}: {line!r}")
            identifier, age, gender, accent, *region = fields
            if accent in {"Australian", "NewZealand"} and region[:1] == ["English"]:
                accent += " English"
                region = region[1:]
            speaker = f"p{int(identifier)}"
            if speaker in speakers:
                raise ValueError(f"Duplicate speaker ID: {speaker}")
            speakers[speaker] = {
                "speaker": speaker,
                "age": int(age),
                "gender": gender,
                "accent": accent,
                "region": " ".join(region) if region else "Not specified",
            }
    return speakers


def load_audio(data_dir, split_names=None):
    rows = []
    formats = Counter()
    if split_names is None:
        split_names = ("test", "train_56")
    for split in split_names:
        folder = SPLITS[split]
        path = data_dir / folder
        if not path.is_dir():
            raise FileNotFoundError(f"Dataset folder not found: {path}")
        files = sorted(path.glob("*.wav"))
        if not files:
            raise ValueError(f"No WAV files found in {path}")
        for wav_path in files:
            match = re.fullmatch(r"(p\d+)_\d+\.wav", wav_path.name, re.IGNORECASE)
            if match is None:
                raise ValueError(f"Unexpected WAV filename: {wav_path}")
            with wave.open(str(wav_path), "rb") as audio:
                rate = audio.getframerate()
                frames = audio.getnframes()
                formats[(rate, audio.getnchannels(), audio.getsampwidth() * 8)] += 1
            rows.append({
                "split": split,
                "speaker": match.group(1).lower(),
                "filename": wav_path.name,
                "seconds": frames / rate,
            })
    return rows, formats


def speaker_totals(rows, speakers):
    totals = defaultdict(lambda: {"files": 0, "seconds": 0.0})
    for row in rows:
        key = (row["split"], row["speaker"])
        totals[key]["files"] += 1
        totals[key]["seconds"] += row["seconds"]
    missing = sorted({speaker for _, speaker in totals} - speakers.keys())
    if missing:
        raise ValueError(f"Audio speakers absent from metadata: {', '.join(missing)}")
    return [
        {"split": split, **speakers[speaker], **values}
        for (split, speaker), values in sorted(totals.items())
    ]


def group_totals(records, field):
    totals = defaultdict(lambda: {"speakers": set(), "files": 0, "seconds": 0.0})
    for row in records:
        group = totals[row[field]]
        group["speakers"].add(row["speaker"])
        group["files"] += row["files"]
        group["seconds"] += row["seconds"]
    return [
        {
            field: key,
            "speakers": len(value["speakers"]),
            "files": value["files"],
            "hours": value["seconds"] / 3600,
        }
        for key, value in sorted(totals.items(), key=lambda item: str(item[0]))
    ]


def print_table(rows, fields):
    formatted = [
        {field: f"{row[field]:.3f}" if isinstance(row[field], float) else str(row[field])
         for field in fields}
        for row in rows
    ]
    widths = {field: max(len(field), *(len(row[field]) for row in formatted))
              for field in fields}
    print("  ".join(field.ljust(widths[field]) for field in fields))
    print("  ".join("-" * widths[field] for field in fields))
    for row in formatted:
        print("  ".join(row[field].ljust(widths[field]) for field in fields))


def find_data_dir():
    for root in (Path.cwd(), *Path.cwd().parents):
        candidate = root / "sound_data"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Run the notebook from the project or its analysis folder.")
