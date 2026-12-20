"""Build a clean, auditable text corpus from locally supplied datasets.

The builder does not download or crawl the web. Every input source must be
listed in a JSON config with its origin and license/terms information.
Supported inputs: TXT (blank-line separated), JSONL (text field), and CSV
(configurable text column).
"""
import argparse
import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d .()-]{7,}\d)(?!\w)")
TAG_RE = re.compile(r"<[^>]{1,500}>")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
INDONESIAN_WORDS = {"yang", "dan", "untuk", "dengan", "adalah", "dari", "dalam", "ini", "itu", "pada", "atau", "tidak", "akan", "sebagai"}
ENGLISH_WORDS = {"the", "and", "for", "with", "is", "are", "of", "to", "in", "this", "that", "from", "not", "as", "by"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value):
    value = html.unescape(str(value))
    value = TAG_RE.sub(" ", value)
    value = CONTROL_RE.sub(" ", value)
    value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip()


def detect_language(text, declared="auto"):
    if declared and declared.lower() not in {"auto", "unknown"}:
        return declared.lower()
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    id_score = len(words & INDONESIAN_WORDS)
    en_score = len(words & ENGLISH_WORDS)
    if id_score == en_score == 0:
        return "unknown"
    return "id" if id_score >= en_score else "en"


def iter_source_records(source, base_dir):
    path = (base_dir / source["path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File sumber tidak ditemukan: {path}")
    fmt = source.get("format", path.suffix.lower().lstrip(".")).lower()
    if fmt == "txt":
        content = path.read_text(encoding="utf-8-sig")
        for record in re.split(r"\n\s*\n", content):
            if record.strip():
                yield record
    elif fmt == "jsonl":
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL rusak: {path}, baris {line_no}") from exc
            if not isinstance(row, dict) or not isinstance(row.get(source.get("text_field", "text")), str):
                raise ValueError(f"Field teks tidak valid: {path}, baris {line_no}")
            yield row[source.get("text_field", "text")]
    elif fmt == "csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            column = source.get("text_field", "text")
            if not reader.fieldnames or column not in reader.fieldnames:
                raise ValueError(f"Kolom '{column}' tidak ditemukan pada {path}")
            for row in reader:
                yield row.get(column, "")
    else:
        raise ValueError(f"Format '{fmt}' belum didukung. Gunakan txt, jsonl, atau csv.")
    return


def build_dataset(config_path, output_dir, min_chars=40, max_chars=20000, overwrite=False):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Config harus memiliki array 'sources' yang tidak kosong.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    texts = []
    source_reports = []
    record_manifest = []
    source_paths = set()
    rejected = Counter()
    language_counts = Counter()
    domain_counts = Counter()

    for source in sources:
        for required in ("name", "path", "url", "license", "language", "domain"):
            if not str(source.get(required, "")).strip():
                raise ValueError(f"Metadata '{required}' wajib diisi untuk setiap sumber.")
        source_path = (config_path.parent / source["path"]).resolve()
        source_paths.add(source_path)
        source_hash = sha256_file(source_path)
        accepted_from_source = 0
        for raw in iter_source_records(source, config_path.parent):
            text = normalize_text(raw)
            if len(text) < min_chars:
                rejected["too_short"] += 1
                continue
            if len(text) > max_chars:
                rejected["too_long"] += 1
                continue
            if EMAIL_RE.search(text) or PHONE_RE.search(text):
                rejected["possible_personal_contact"] += 1
                continue
            fingerprint = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
            if fingerprint in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(fingerprint)
            language = detect_language(text, source["language"])
            domain = str(source["domain"]).strip().lower()
            texts.append(text)
            accepted_from_source += 1
            language_counts[language] += 1
            domain_counts[domain] += 1
            record_manifest.append({
                "id": fingerprint,
                "source": source["name"],
                "source_url": source["url"],
                "license": source["license"],
                "language": language,
                "domain": domain,
                "characters": len(text),
            })
        source_reports.append({
            "name": source["name"],
            "path": source["path"],
            "url": source["url"],
            "license": source["license"],
            "language_declared": source["language"],
            "domain": source["domain"],
            "file_sha256": source_hash,
            "records_accepted": accepted_from_source,
        })

    if len(texts) < 3:
        raise ValueError("Kurang dari tiga record bersih dan unik. Tambahkan sumber/record yang sesuai.")

    dataset_path = output_dir / "dataset.txt"
    manifest_path = output_dir / "dataset_manifest.json"
    if dataset_path.resolve() in source_paths or manifest_path.resolve() in source_paths:
        raise ValueError("Lokasi output tidak boleh sama dengan salah satu file sumber.")
    if not overwrite and (dataset_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            f"Output dataset sudah ada di {output_dir}. Gunakan overwrite=True "
            "atau --overwrite setelah memastikan file lama boleh diganti."
        )
    temporary = output_dir / "dataset.txt.tmp"
    temporary.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    temporary.replace(dataset_path)
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_file": dataset_path.name,
        "dataset_sha256": sha256_file(dataset_path),
        "records_total": len(texts),
        "characters_total": sum(map(len, texts)),
        "language_counts": dict(sorted(language_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "rejected_counts": dict(sorted(rejected.items())),
        "sources": source_reports,
        "records": record_manifest,
        "policy_notes": [
            "Input files were supplied locally; this tool does not crawl or download web content.",
            "Source license metadata is recorded, not legally verified by the tool.",
            "Contact-pattern filtering is heuristic and does not guarantee removal of all personal data.",
            "Review source terms, samples, provenance, and privacy before training or redistribution.",
        ],
    }
    manifest_tmp = output_dir / "dataset_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_tmp.replace(manifest_path)
    return {
        "dataset": str(dataset_path),
        "manifest": str(manifest_path),
        "records_total": len(texts),
        "characters_total": manifest["characters_total"],
        "language_counts": manifest["language_counts"],
        "domain_counts": manifest["domain_counts"],
        "rejected_counts": manifest["rejected_counts"],
        "dataset_sha256": manifest["dataset_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="data/sources.json")
    parser.add_argument("--output-dir", default="data/built")
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument("--max-chars", type=int, default=20000)
    parser.add_argument("--overwrite", action="store_true", help="Izinkan mengganti dataset dan manifest output yang sudah ada")
    args = parser.parse_args()
    if args.min_chars < 1 or args.max_chars < args.min_chars:
        parser.error("Batas karakter tidak valid.")
    report = build_dataset(args.config, args.output_dir, args.min_chars, args.max_chars, args.overwrite)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
