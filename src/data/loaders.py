"""
Loaders that normalize the public benchmark sources listed in Table 1 of
the RareSight proposal into the shared ``Case`` schema.

IMPORTANT — schema notes (read before running on a new dataset release):

* RareBench (github.com/chenxz1111/RareBench, HuggingFace chenxz/RareBench)
  ships each split with a documented schema: ``Phenotype`` (list of HPO
  codes) and ``RareDisease`` (list of disease codes in OMIM / Orphanet /
  CCRD format). ``load_rarebench_json`` expects a JSON export of that
  schema (``datasets.Dataset.to_json()`` after loading with the
  ``datasets`` library — see scripts/01_download_data.sh).

* GA4GH Phenopacket Store (github.com/monarch-initiative/phenopacket-store)
  releases a versioned ZIP of individual ``*.json`` Phenopackets that
  follow the fixed GA4GH Phenopacket Schema. ``load_phenopacket_directory``
  parses that schema directly (phenotypicFeatures[].type.id for HPO terms,
  interpretations[].diagnosis.disease.id for the label) and is the most
  schema-stable loader in this file.

* RareArena (github.com/zhao-zy15/RareArena) and GraphRareBench
  (github.com/GUI0609/GraphRareBench) publish their own JSON/JSONL export
  formats that may change between releases. ``load_generic_jsonl`` takes
  explicit field-name arguments so you can point it at whatever the
  current release calls the id / phenotype-list / diagnosis-code fields
  without editing this file — check the dataset's own README for the
  authoritative field names for the release you download.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from .schema import Case


def load_rarebench_json(path: str | Path, source_tag: str = "RareBench") -> List[Case]:
    """Load a RareBench subset exported to JSON (list of records with
    ``Phenotype`` and ``RareDisease`` fields, per the official dataset card)."""
    path = Path(path)
    records = json.loads(path.read_text(encoding="utf-8"))
    cases: List[Case] = []
    for i, rec in enumerate(records):
        hpo = rec.get("Phenotype") or rec.get("phenotype") or []
        diseases = rec.get("RareDisease") or rec.get("rare_disease") or []
        if not hpo or not diseases:
            continue
        # RareBench allows multiple acceptable disease-code namespaces for the
        # same ground truth; we keep the first as the canonical label and stash
        # the rest, since split assignment must key off one canonical id.
        cases.append(
            Case(
                case_id=rec.get("id", f"{path.stem}_{i}"),
                hpo_terms=list(hpo),
                disease_id=str(diseases[0]),
                source=f"{source_tag}-{path.stem}",
                extra={"alt_disease_ids": diseases[1:]},
            )
        )
    return cases


def load_phenopacket_directory(directory: str | Path, source_tag: str = "PhenopacketStore") -> List[Case]:
    """Parse a directory of GA4GH Phenopacket JSON files (as unpacked from
    Phenopacket Store's all_phenopackets.zip) into Cases."""
    directory = Path(directory)
    cases: List[Case] = []
    for fp in sorted(directory.rglob("*.json")):
        try:
            pkt = json.loads(fp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        hpo_terms = [
            feat["type"]["id"]
            for feat in pkt.get("phenotypicFeatures", [])
            if not feat.get("excluded", False) and "type" in feat and "id" in feat["type"]
        ]
        disease_id = None
        for interp in pkt.get("interpretations", []):
            diag = interp.get("diagnosis", {})
            disease = diag.get("disease", {})
            if disease.get("id"):
                disease_id = disease["id"]
                break
        if not hpo_terms or not disease_id:
            continue
        cases.append(
            Case(
                case_id=pkt.get("id", fp.stem),
                hpo_terms=hpo_terms,
                disease_id=disease_id,
                source=source_tag,
                disease_name=pkt.get("interpretations", [{}])[0]
                .get("diagnosis", {})
                .get("disease", {})
                .get("label"),
            )
        )
    return cases


def load_generic_jsonl(
    path: str | Path,
    id_field: str = "case_id",
    hpo_field: str = "hpo_terms",
    disease_field: str = "disease_id",
    source_tag: str = "generic",
    jsonl: bool = True,
) -> List[Case]:
    """
    Flexible loader for JSON/JSONL exports with configurable field names.
    Use this for RareArena / GraphRareBench releases (point the *_field
    arguments at whatever the current release's schema calls each column;
    check the dataset README, since these two benchmarks' exact field
    names are not guaranteed stable release-to-release).
    """
    path = Path(path)
    cases: List[Case] = []
    if jsonl:
        lines: Iterable[str] = path.read_text(encoding="utf-8").splitlines()
        records = (json.loads(l) for l in lines if l.strip())
    else:
        records = json.loads(path.read_text(encoding="utf-8"))
    for i, rec in enumerate(records):
        hpo = rec.get(hpo_field)
        disease = rec.get(disease_field)
        if not hpo or not disease:
            continue
        if isinstance(disease, list):
            disease = disease[0]
        cases.append(
            Case(
                case_id=str(rec.get(id_field, f"{path.stem}_{i}")),
                hpo_terms=list(hpo),
                disease_id=str(disease),
                source=source_tag,
            )
        )
    return cases


def load_csv(
    path: str | Path,
    id_col: str = "case_id",
    hpo_col: str = "hpo_terms",
    disease_col: str = "disease_id",
    delimiter: str = ",",
    hpo_sep: str = "|",
    source_tag: str = "csv",
) -> List[Case]:
    """Generic CSV loader: hpo_col is a delimiter-joined string of HPO ids
    (default '|'-separated), e.g. 'HP:0001250|HP:0000252'."""
    path = Path(path)
    cases: List[Case] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        for i, row in enumerate(reader):
            hpo_terms = [t.strip() for t in row[hpo_col].split(hpo_sep) if t.strip()]
            if not hpo_terms or not row.get(disease_col):
                continue
            cases.append(
                Case(
                    case_id=row.get(id_col, f"{path.stem}_{i}"),
                    hpo_terms=hpo_terms,
                    disease_id=row[disease_col],
                    source=source_tag,
                )
            )
    return cases


def load_cases_json(path: str | Path) -> List[Case]:
    """Load a split file written by ``src/data/preprocess.py`` (train.json /
    seen_test.json / unseen_test.json) back into a list of Case objects."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Case(
            case_id=r["case_id"],
            hpo_terms=r["hpo_terms"],
            disease_id=r["disease_id"],
            source=r.get("source", "unknown"),
            disease_name=r.get("disease_name"),
        )
        for r in records
    ]


LOADER_REGISTRY: Dict[str, Callable[..., List[Case]]] = {
    "rarebench_json": load_rarebench_json,
    "phenopacket_directory": load_phenopacket_directory,
    "generic_jsonl": load_generic_jsonl,
    "csv": load_csv,
}
