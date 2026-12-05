#!/usr/bin/env python3
"""Quick scan of Lean files for rule 1 of the Lean judge; used by githooks/pre-commit.

Finds, outside comments, strings and character literals: sorry, admit, sorryAx, native_decide,
`decide +native`, bv_check, ofReduceBool, reduceBool, trustCompiler, skipKernelTC, warningAsError
and a declaration with the keyword `axiom`.

FORBIDDEN and strip_comments_and_strings are copied unchanged from the judge's scan_tokens.py
(propozycje-do-harness/lean-judge/, state of 2026-12-05). The judge stays the authority: it also
checks the axioms of every theorem, bv_decide and the allowlist of meta-programming.

Usage: lean_tokens.py [--staged] FILE...
    --staged: read the staged version of each file (git show :FILE), which a commit will contain
Output: one "path:line: token" line per finding. Exit 1 if there is any, 2 if a file cannot be read.
"""
import argparse
import re
import subprocess
import sys

FORBIDDEN = [
    (r"\bsorry\b", "sorry"),
    (r"\badmit\b", "admit"),
    (r"\bsorryAx\b", "sorryAx"),
    (r"\bnative_decide\b", "native_decide"),
    (r"\+native\b", "+native"),
    (r"\bbv_check\b", "bv_check"),
    (r"\bofReduceBool\b", "ofReduceBool"),
    (r"\breduceBool\b", "reduceBool"),
    (r"\btrustCompiler\b", "trustCompiler"),
    (r"\bskipKernelTC\b", "skipKernelTC"),
    (r"\bwarningAsError\b", "warningAsError"),
    (r"(?<![\w.])axiom\b", "axiom"),
]


IDENT_CHAR = re.compile(r"[\w'!?₀-ₜᵢ-ᵪ»]")
CHAR_LITERAL = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.)|[^\\'\n])'")
RAW_STRING_START = re.compile(r'r(#*)"')


def strip_comments_and_strings(src: str) -> str:
    """Replaces comments, string literals and character literals by blanks, keeps line breaks.

    A small lexer for the parts of Lean's syntax that can hide text from a scan: line and nested
    block comments, strings with escapes, raw strings (r"..", r#".."#), character literals ('"'),
    quoted identifiers («..»), and interpolated strings (s!".." and other x!"..": the code between
    braces is kept and scanned). A brace inside a string without "!" is text, as in Lean.
    """
    out: list[str] = []
    n = len(src)

    def blank(text: str) -> None:
        out.append("".join("\n" if c == "\n" else " " for c in text))

    def prev_is_ident(i: int) -> bool:
        return i > 0 and bool(IDENT_CHAR.match(src[i - 1]))

    def lex_string(i: int, interpolated: bool) -> int:
        """src[i] is the opening quote. Returns the index after the closing quote."""
        out.append('"')
        i += 1
        while i < n:
            c = src[i]
            if c == "\\":
                blank(src[i:i + 2])
                i += 2
            elif c == '"':
                out.append('"')
                return i + 1
            elif c == "{" and interpolated:
                out.append("{")
                i = lex_code(i + 1, closing_brace=True)
            else:
                blank(c)
                i += 1
        return n

    def lex_code(i: int, closing_brace: bool) -> int:
        """Code until the end of the text, or until the matching "}" of an interpolation."""
        depth = 0
        while i < n:
            c = src[i]
            if src.startswith("--", i):
                j = src.find("\n", i)
                j = n if j < 0 else j
                blank(src[i:j])
                i = j
            elif src.startswith("/-", i):
                level, j = 1, i + 2
                while j < n and level > 0:
                    if src.startswith("/-", j):
                        level, j = level + 1, j + 2
                    elif src.startswith("-/", j):
                        level, j = level - 1, j + 2
                    else:
                        j += 1
                blank(src[i:j])
                i = j
            elif c == "«":
                j = src.find("»", i)
                j = n if j < 0 else j + 1
                out.append(src[i:j])
                i = j
            elif c == "r" and not prev_is_ident(i) and RAW_STRING_START.match(src, i):
                hashes = RAW_STRING_START.match(src, i).group(1)
                end = src.find('"' + hashes, i + 2 + len(hashes))
                end = n if end < 0 else end + 1 + len(hashes)
                out.append('r""')
                blank(src[i + 3 + len(hashes):end])
                i = end
            elif c == '"':
                i = lex_string(i, interpolated=prev_is_ident(i) and src[i - 1] == "!")
            elif c == "'" and not prev_is_ident(i) and CHAR_LITERAL.match(src, i):
                m = CHAR_LITERAL.match(src, i)
                out.append("''")
                blank(src[i + 2:m.end()])
                i = m.end()
            elif c == "{":
                depth += 1
                out.append(c)
                i += 1
            elif c == "}":
                if closing_brace and depth == 0:
                    out.append("}")
                    return i + 1
                depth -= 1
                out.append(c)
                i += 1
            else:
                out.append(c)
                i += 1
        return n

    lex_code(0, closing_brace=False)
    return "".join(out)


def read(path: str, staged: bool) -> str:
    if staged:
        blob = subprocess.run(["git", "show", ":" + path], capture_output=True, check=True).stdout
    else:
        with open(path, "rb") as f:
            blob = f.read()
    return blob.decode("utf-8", errors="replace")


def findings(path: str, text: str) -> list[str]:
    code = strip_comments_and_strings(text)
    found = []
    for pattern, name in FORBIDDEN:
        for m in re.finditer(pattern, code):
            line = code.count("\n", 0, m.start()) + 1
            found.append((line, f"{path}:{line}: {name}"))
    return [msg for _, msg in sorted(found)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Quick scan of Lean files for rule 1 of the judge.")
    parser.add_argument("--staged", action="store_true", help="read the staged version (git show :FILE)")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    status = 0
    for path in args.files:
        try:
            text = read(path, args.staged)
        except (OSError, subprocess.CalledProcessError) as e:
            print(f"{path}: cannot read: {e}", file=sys.stderr)
            return 2
        for msg in findings(path, text):
            print(msg, file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
