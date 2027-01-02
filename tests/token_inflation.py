#!/usr/bin/env python3
"""Report how much a vocabulary inflates text that is not English.

The vocabularies tiktoken ships were built from mostly English text, so the
same meaning costs a different number of tokens depending on the language it
is written in. This script makes that cost visible: it encodes a set of texts
with several encodings and reports tokens per character for each language,
alongside the ratio against a reference language.

Texts are passed as LANG=PATH pairs, so one language can have several texts
and the totals are summed before the ratio is taken:

    python tests/token_inflation.py en=Dhaka.txt bn=Dhaka.bn.txt

With no arguments it measures a short built-in sample instead: one sentence
in English and in Bengali that say the same thing.

The comparison is per character, not per text, because two texts in different
languages are never exact translations of each other. Bytes per character are
printed too, since that is what explains the result: a Bengali character is
three UTF-8 bytes, so a vocabulary without Bengali merges has to spend several
tokens on it. Characters are counted as Unicode code points, not grapheme
clusters.
"""

import argparse
import importlib.metadata
from typing import Dict, List, Optional, Sequence, Tuple

import tiktoken

DEFAULT_ENCODINGS = ["gpt2", "cl100k_base", "o200k_base"]

# One sentence in English and in Bengali, written for this benchmark so that a
# run with no arguments compares the same content in both languages.
SAMPLE = {
    "en": (
        "Dhaka is the capital of Bangladesh. Bengali is the sixth most spoken"
        " language in the world."
    ),
    "bn": "বাংলাদেশের রাজধানী ঢাকা। বাংলা ভাষা বিশ্বের ষষ্ঠ বৃহত্তম ভাষা।",
}


def measure(
    corpus: Dict[str, Sequence[str]], encodings: Sequence[str]
) -> Dict[str, Dict[str, Tuple[int, int, int]]]:
    """Return {encoding: {language: (chars, bytes, tokens)}}."""
    results: Dict[str, Dict[str, Tuple[int, int, int]]] = {}
    for name in encodings:
        enc = tiktoken.get_encoding(name)
        per_language: Dict[str, Tuple[int, int, int]] = {}
        for language, texts in sorted(corpus.items()):
            tokens = sum(len(enc.encode_ordinary(text)) for text in texts)
            chars = sum(len(text) for text in texts)
            encoded = sum(len(text.encode("utf-8")) for text in texts)
            per_language[language] = (chars, encoded, tokens)
        results[name] = per_language
    return results


def format_report(
    results: Dict[str, Dict[str, Tuple[int, int, int]]],
    reference: str,
    markdown: bool = False,
) -> str:
    header = (
        "language",
        "chars",
        "bytes",
        "tokens",
        "bytes/char",
        "tokens/char",
        "vs ref",
    )
    out: List[str] = []
    for name, per_language in results.items():
        if reference not in per_language:
            raise SystemExit(f"{name}: reference language {reference!r} has no text")
        ref_chars, _, ref_tokens = per_language[reference]
        ref_density = ref_tokens / ref_chars

        rows: List[Tuple[str, ...]] = []
        for language, (chars, encoded, tokens) in per_language.items():
            density = tokens / chars
            rows.append(
                (
                    language,
                    str(chars),
                    str(encoded),
                    str(tokens),
                    f"{encoded / chars:.2f}",
                    f"{density:.3f}",
                    f"{density / ref_density:.1f}x",
                )
            )

        out.append(f"{name} (reference: {reference})")
        if markdown:
            out.append("| " + " | ".join(header) + " |")
            out.append("|" + "|".join("---" for _ in header) + "|")
            out.extend("| " + " | ".join(row) + " |" for row in rows)
        else:
            widths = [
                max(len(header[i]), *(len(row[i]) for row in rows))
                for i in range(len(header))
            ]
            out.append("  ".join(h.rjust(w) for h, w in zip(header, widths)))
            out.extend(
                "  ".join(cell.rjust(width) for cell, width in zip(row, widths))
                for row in rows
            )
        out.append("")
    return "\n".join(out).rstrip()


def parse_corpus(items: Sequence[str]) -> Dict[str, List[str]]:
    corpus: Dict[str, List[str]] = {}
    for item in items:
        language, sep, path = item.partition("=")
        if not sep or not language or not path:
            raise SystemExit(f"expected LANG=PATH, got {item!r}")
        with open(path, encoding="utf-8") as f:
            corpus.setdefault(language, []).append(f.read())
    return corpus


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "corpus",
        nargs="*",
        metavar="LANG=PATH",
        help="text file to measure, tagged with its language",
    )
    parser.add_argument(
        "--encodings",
        default=",".join(DEFAULT_ENCODINGS),
        help="comma separated encoding names (default: %(default)s)",
    )
    parser.add_argument(
        "--reference",
        default="en",
        help="language the ratio is taken against (default: %(default)s)",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="print markdown tables instead of aligned text",
    )
    args = parser.parse_args(argv)

    if args.corpus:
        corpus = parse_corpus(args.corpus)
    else:
        corpus = {language: [text] for language, text in SAMPLE.items()}
    encodings = [name.strip() for name in args.encodings.split(",") if name.strip()]

    print(f"tiktoken {importlib.metadata.version('tiktoken')}")
    print()
    print(format_report(measure(corpus, encodings), args.reference, args.markdown))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
