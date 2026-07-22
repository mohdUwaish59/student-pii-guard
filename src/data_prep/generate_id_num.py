"""
Generate synthetic training records that contain ID_NUM spans.

The community synthetic dataset (alejopaullier/pii-external-dataset) has zero
ID_NUM examples. This module closes that gap with template-based generation
calibrated against the real PIILO distribution:
  - 77/78 real spans are single tokens (no spaces inside the ID)
  - char length 5-19, avg 12.1
  - ~75% pure digits, ~23% alphanumeric, ~2% other

Output is in PIILO JSON schema (document, full_text, tokens,
trailing_whitespace, labels) so it can be loaded with loaders.load_json()
and merged with loaders.merge_datasets().

All generated IDs are random strings — no real student data (CLAUDE.md §1).
"""

from __future__ import annotations

import json
import random
import string
import uuid
from pathlib import Path

# Templates: {id} is always surrounded by spaces to guarantee it becomes a
# single clean token. Varied so the model sees diverse sentence contexts.
_TEMPLATES = [
    "My student ID is {id} and I have been enrolled here for two years.",
    "I registered for this course under the student number {id} last spring.",
    "Please reference my enrollment ID {id} when contacting the registrar office.",
    "My university identification number {id} was assigned at the time of admission.",
    "To pull up my academic records please use the number {id} in the database.",
    "I am listed in the administration system under the student ID {id} for all purposes.",
    "When applying for financial aid I submitted my student number {id} on the forms.",
    "The institution assigned me the identifier {id} when I first enrolled in the program.",
    "My record is stored under the number {id} according to the registrar.",
    "I verified my account last semester using my student ID {id} as required.",
    "All submitted assignments should include my registration number {id} in the header.",
    "I include my student ID {id} on every official communication with the department.",
    "The student portal recognizes me by my identification number {id} every time I log in.",
    "My academic file is indexed under the number {id} in the university records system.",
    "For any administrative correspondence my student ID on file is {id} in their system.",
    "I was issued the ID number {id} upon completing the enrollment process last year.",
    "The bursar office has my payment history filed under student number {id} for reference.",
    "My library access is linked to my student ID {id} which I received at orientation.",
    "The advising office knows me by my registration number {id} in their scheduling tool.",
    "I quote my student identification number {id} whenever I call the support helpdesk.",
]


def _fake_id(rng: random.Random) -> str:
    """
    Generate a random fake student ID calibrated to the real PIILO distribution.
    All-digits: 75%, alphanumeric: 25%. Length: 6-14 chars (real: 5-19, avg 12.1).
    """
    style = rng.choices(["digits", "alphanum"], weights=[75, 25])[0]
    if style == "digits":
        length = rng.randint(6, 14)
        return "".join(rng.choices(string.digits, k=length))
    else:
        variant = rng.choices(["prefix", "year"], weights=[60, 40])[0]
        if variant == "prefix":
            prefix = rng.choice(["STU", "ID", "EN", "REG", "A", "S"])
            digits = "".join(rng.choices(string.digits, k=rng.randint(5, 8)))
            return prefix + digits
        else:
            year = rng.randint(2010, 2024)
            digits = "".join(rng.choices(string.digits, k=rng.randint(4, 6)))
            return f"{year}{digits}"


def _tokenize(text: str) -> tuple[list[str], list[bool]]:
    """
    Whitespace tokenizer that produces trailing_whitespace flags matching
    the PIILO convention: tokens_to_text(tokens, trailing_ws) == text.
    Templates use single spaces only, so this is straightforward.
    """
    tokens = text.split(" ")
    trailing_ws = [True] * (len(tokens) - 1) + [False]
    return tokens, trailing_ws


def generate_records(n: int = 500, seed: int = 0) -> list[dict]:
    """
    Return n synthetic records in PIILO schema, each containing one ID_NUM span.
    Safe to pass directly to loaders.label_distribution or merge.tag_source.
    """
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        template = rng.choice(_TEMPLATES)
        fake_id = _fake_id(rng)
        full_text = template.replace("{id}", fake_id)
        tokens, trailing_ws = _tokenize(full_text)

        labels = []
        for tok in tokens:
            # strip trailing punctuation before comparing — handles "ID." edge case
            if tok.rstrip(".,;:!?") == fake_id:
                labels.append("B-ID_NUM")
            else:
                labels.append("O")

        records.append({
            "document": str(uuid.uuid4()),
            "full_text": full_text,
            "tokens": tokens,
            "trailing_whitespace": trailing_ws,
            "labels": labels,
        })
    return records


def save(records: list[dict], path: str | Path) -> None:
    Path(path).write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Generate synthetic ID_NUM records")
    p.add_argument("--n", type=int, default=500, help="Number of records to generate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/raw/synthetic/id_num_synthetic.json")
    args = p.parse_args()

    recs = generate_records(n=args.n, seed=args.seed)
    save(recs, args.out)
    id_count = sum(1 for r in recs for l in r["labels"] if l == "B-ID_NUM")
    print(f"Generated {len(recs)} records with {id_count} ID_NUM spans -> {args.out}")
