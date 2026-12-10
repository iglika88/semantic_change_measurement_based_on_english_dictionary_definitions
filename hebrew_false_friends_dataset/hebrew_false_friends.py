"""Identify Biblical–Modern Hebrew false-friend candidates.

Install: pip install numpy pandas lxml scikit-learn sentence-transformers openpyxl
Usage: python hebrew_false_friends.py --modern path/to/kaikki-hebrew.jsonl
Biblical XML files are downloaded automatically if absent.
"""
import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from lxml import etree

BASE = "https://raw.githubusercontent.com/openscriptures/HebrewLexicon/master"
NS = {"h": "http://openscriptures.github.com/morphhb/namespace"}
NIQQUD = re.compile(r"[\u0591-\u05C7]")
ALLOWED_POS = {"noun", "verb", "adjective", "adverb", "preposition"}
MODELS = {
    "English": "sentence-transformers/all-MiniLM-L6-v2",
    "Multilingual": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}


def normalize_hebrew(word):
    return NIQQUD.sub(
        "", unicodedata.normalize("NFKC", word or "")
    )

def biblical_pos(raw):
    raw = (raw or "").lower().strip()

    if raw.startswith("n.pr"):
        return "proper noun"
    if raw.startswith("n.") or raw.startswith("subst"):
        return "noun"
    if raw.startswith("vb") or raw == "v":
        return "verb"
    if raw.startswith("adj") or raw == "a":
        return "adjective"
    if raw.startswith("adv"):
        return "adverb"
    if "prep" in raw:
        return "preposition"
    return "other"

def modern_pos(raw):
    return {
        "noun": "noun",
        "verb": "verb",
        "adj": "adjective",
        "adv": "adverb",
        "prep": "preposition",
        "phrase": "phrase",
        "name": "proper noun",
    }.get(raw, "other")

HISTORICAL = re.compile(
    r"\b(biblical|archaic|obsolete|dated|historical|"
    r"historic|antiquated|ancient hebrew|old hebrew)\b",
    re.I
)

FORM_OF = re.compile(
    r"\b(form[- ]of|alt[- ]of|alternative[- ]form|"
    r"inflection[- ]of|plural[- ]of|singular[- ]of|"
    r"conjugation[- ]of|misspelling)\b",
    re.I
)

# Definitions ABOUT words rather than definitions OF words
METATEXT = re.compile(
    r"\b(word of (?:unclear|unknown|uncertain) meaning|"
    r"meaning (?:is|remains) (?:unclear|unknown|uncertain)|"
    r"further details are uncertain|"
    r"occurring once in (?:the )?bible|"
    r"hapax legomenon|"
    r"etymology (?:is|unknown)|"
    r"definition (?:is|unknown))\b",
    re.I
)

# Identifiable proper names appearing as common-noun glosses
PROPER_NAME_GLOSS = re.compile(
    r"\b(the ancient city of|a city in|"
    r"a town in|a biblical place|"
    r"a personal name|a proper name)\b",
    re.I
)

# Isolated BDB extraction artefacts
BDB_FRAGMENTS = {
    "s", "-place", "and", "of", "the",
    "etc", "cf", "qv"
}

# Only remove parentheses if there is meaningful text
# outside them; do not remove complete parenthetical glosses.
PARENS = re.compile(r"\s*\([^()]*\)")


def flatten(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [
            x for v in value.values() for x in flatten(v)
        ]
    if isinstance(value, list):
        return [x for v in value for x in flatten(v)]
    return [str(value)]

def historical(value):
    return any(
        HISTORICAL.search(
            re.sub(r"\bpost[- ]biblical\b", "", str(x), flags=re.I)
        )
        for x in flatten(value)
    )

def is_form_of(s):
    if s.get("form_of") or s.get("alt_of"):
        return True

    if any(
        FORM_OF.search(str(x))
        for x in flatten(s.get("tags"))
        + flatten(s.get("raw_tags"))
    ):
        return True

    glosses = s.get("glosses") or []
    return bool(glosses) and all(
        FORM_OF.search(str(g)) for g in glosses
    )

def clean_definition(text, source):
    original = re.sub(r"\s+", " ", str(text)).strip()
    if not original:
        return None

    # Remove clear metalinguistic descriptions
    if METATEXT.search(original):
        return None

    # Remove identifiable proper-name descriptions
    if PROPER_NAME_GLOSS.search(original):
        return None

    if source == "BDB":
        if original.lower().strip(" .;:,") in BDB_FRAGMENTS:
            return None

        # Inflected example phrases are not lexical glosses
        if re.match(
            r"^(and they|and he|and she|and it)\b",
            original, re.I
        ):
            return None

    cleaned = original

    # Remove explanatory parentheses, but preserve
    # the text if removing them would leave no gloss.
    without_parens = PARENS.sub("", cleaned).strip()
    if without_parens and re.search(r"[A-Za-z]", without_parens):
        cleaned = without_parens

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ;,.")

    if not cleaned or not re.search(r"[A-Za-z]", cleaned):
        return None

    return cleaned


def build_matches(bdb_path, index_path, modern_path):
    bdb_tree = etree.parse(bdb_path)
    li_tree = etree.parse(index_path)

    bdb_by_id = {
        entry.get("id"): entry
        for entry in bdb_tree.xpath(
            "//h:entry[@id]", namespaces=NS
        )
    }

    biblical_index = defaultdict(set)

    for entry in li_tree.xpath("//h:entry", namespaces=NS):
        forms = [
            normalize_hebrew(w.text)
            for w in entry.xpath(".//h:w", namespaces=NS)
            if w.text
        ]

        ids = [
            x.get("bdb")
            for x in entry.xpath(
                ".//h:xref[@bdb]", namespaces=NS
            )
            if x.get("bdb")
        ]

        for form in forms:
            biblical_index[form].update(ids)

    modern_all = defaultdict(list)

    with open(modern_path, encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if entry.get("lang") == "Hebrew":
                key = normalize_hebrew(entry.get("word", ""))
                modern_all[key].append(entry)

    modern_defs = defaultdict(lambda: defaultdict(list))

    for word, entries in modern_all.items():
        for entry in entries:
            pos = modern_pos(entry.get("pos", ""))

            if pos not in ALLOWED_POS:
                continue

            if historical(entry.get("tags")):
                continue

            for sense in entry.get("senses", []):
                if is_form_of(sense):
                    continue

                if historical(sense.get("tags")) or historical(
                    sense.get("raw_tags")
                ):
                    continue

                # Qualifier at the beginning of a gloss
                raw_glosses = (
                    sense.get("raw_glosses")
                    or sense.get("glosses")
                    or []
                )
                if any(
                    historical(m.group(1))
                    for g in raw_glosses
                    if (m := re.match(r"^\s*\(([^)]*)\)", str(g)))
                ):
                    continue

                for gloss in sense.get("glosses") or []:
                    cleaned = clean_definition(gloss, "Modern")
                    if cleaned:
                        modern_defs[word][pos].append(cleaned)

    biblical_defs = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    for word, ids in biblical_index.items():
        for bid in ids:
            entry = bdb_by_id.get(bid)
            if entry is None:
                continue

            pos_nodes = entry.xpath("./h:pos", namespaces=NS)
            if not pos_nodes:
                continue

            raw_pos = " ".join(pos_nodes[0].itertext())
            pos = biblical_pos(raw_pos)

            if pos not in ALLOWED_POS:
                continue

            for node in entry.xpath(".//h:def", namespaces=NS):
                gloss = " ".join(node.itertext())
                cleaned = clean_definition(gloss, "BDB")

                if cleaned:
                    biblical_defs[word][pos][bid].append(cleaned)

    matches = []

    for word in sorted(set(biblical_defs) & set(modern_defs)):
        shared_pos = set(biblical_defs[word]) & set(modern_defs[word])

        for pos in sorted(shared_pos):
            by_id = biblical_defs[word][pos]

            old = list(dict.fromkeys(
                d for defs in by_id.values() for d in defs
            ))
            new = list(dict.fromkeys(modern_defs[word][pos]))

            if not old or not new:
                continue

            matches.append({
                "Word": word,
                "POS": pos,
                "BDB IDs": ", ".join(sorted(by_id)),
                "Biblical": old,
                "Modern": new
            })

    return matches

def score_matches(matches):
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_distances

    if not matches:
        raise ValueError("No matching lemma/POS pairs found.")
    definitions = list(dict.fromkeys(
        d for m in matches for d in m["Biblical"] + m["Modern"]
    ))
    idx = {d: i for i, d in enumerate(definitions)}
    vectors = {
        name: SentenceTransformer(model).encode(
            definitions, normalize_embeddings=True, batch_size=64,
            show_progress_bar=True
        )
        for name, model in MODELS.items()
    }

    rows = []
    for m in matches:
        old, new = m["Biblical"], m["Modern"]
        row = {
            "Word": m["Word"], "POS": m["POS"],
            "Biblical definitions": " | ".join(old),
            "Modern definitions": " | ".join(new),
            "BDB IDs": m["BDB IDs"],
        }
        for name, vec in vectors.items():
            distances = cosine_distances(
                vec[[idx[d] for d in old]], vec[[idx[d] for d in new]]
            )
            i, j = np.unravel_index(distances.argmin(), distances.shape)
            row[f"{name} distance"] = float(np.clip(distances[i, j], 0, 1))
            row[f"{name} closest Biblical"] = old[i]
            row[f"{name} closest Modern"] = new[j]
        rows.append(row)
    return pd.DataFrame(rows)


def select_candidates(scores, english_threshold=0.60, multilingual_threshold=0.45):
    # Apply both thresholds before rounding distances for display.
    return scores.loc[
        (scores["English distance"] >= english_threshold)
        & (scores["Multilingual distance"] >= multilingual_threshold)
    ].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modern", required=True, type=Path,
                        help="Modern Hebrew Kaikki/Wiktionary JSONL")
    parser.add_argument("--biblical-dir", type=Path, default=Path("dictionaries"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--english-threshold", type=float, default=0.60)
    parser.add_argument("--multilingual-threshold", type=float, default=0.45)
    args = parser.parse_args()
    for threshold in (args.english_threshold, args.multilingual_threshold):
        if not 0 <= threshold <= 1:
            parser.error("Thresholds must be between 0 and 1.")
    if not args.modern.is_file():
        parser.error("Modern Hebrew JSONL file not found.")

    args.biblical_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("BrownDriverBriggs.xml", "LexicalIndex.xml"):
        path = args.biblical_dir / filename
        if not path.exists():
            urlretrieve(f"{BASE}/{filename}", path)

    matches = build_matches(
        args.biblical_dir / "BrownDriverBriggs.xml",
        args.biblical_dir / "LexicalIndex.xml", args.modern
    )
    scores = score_matches(matches)
    candidates = select_candidates(
        scores, args.english_threshold, args.multilingual_threshold
    )
    distance_cols = ["English distance", "Multilingual distance"]
    candidates["Human category (0-3)"] = ""
    candidates["Annotation notes"] = ""

    # Retain full precision in the all-pairs export for later threshold changes.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output_dir / "hebrew_all_pairs.csv",
                  index=False, encoding="utf-8-sig")
    candidates[distance_cols] = candidates[distance_cols].round(4)
    candidates = candidates.sort_values(distance_cols, ascending=False)
    candidates.to_csv(args.output_dir / "hebrew_ff_candidates.csv",
                      index=False, encoding="utf-8-sig")
    candidates.to_excel(args.output_dir / "hebrew_ff_annotation.xlsx", index=False)

    print(f"Matched lemma/POS pairs: {len(scores)}")
    print(f"Candidates (AND rule): {len(candidates)}")
    print(f"Candidate rate: {100 * len(candidates) / len(scores):.2f}%")
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
