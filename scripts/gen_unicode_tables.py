# Generates src/unicode_tables.rs (\p{L} / \p{N} / \p{M} / case ranges) for the BPE pre-tokenizer.
# Usage: python scripts/gen_unicode_tables.py src/unicode_tables.rs
import unicodedata, sys
def ranges(pred):
    out, start = [], None
    for cp in range(0x110000):
        ok = pred(cp)
        if ok and start is None: start = cp
        if not ok and start is not None: out.append((start, cp - 1)); start = None
    if start is not None: out.append((start, 0x10FFFF))
    return out
letter = ranges(lambda c: unicodedata.category(chr(c)).startswith("L"))
number = ranges(lambda c: unicodedata.category(chr(c)).startswith("N"))
mark = ranges(lambda c: unicodedata.category(chr(c)).startswith("M"))
upper = ranges(lambda c: unicodedata.category(chr(c)) in ("Lu", "Lt"))
lower = ranges(lambda c: unicodedata.category(chr(c)) == "Ll")
def emit(name, rs, doc):
    lines = [f"/// {doc}", f"pub static {name}: &[(u32, u32)] = &["]
    row = []
    for a, b in rs:
        row.append(f"(0x{a:X}, 0x{b:X})")
        if len(row) == 6: lines.append("    " + ", ".join(row) + ","); row = []
    if row: lines.append("    " + ", ".join(row) + ",")
    lines.append("];")
    return "\n".join(lines)
src = [
    "//! Unicode general-category tables used by the BPE pre-tokenizer.",
    "//!",
    f"//! GENERATED from Python `unicodedata` (Unicode {unicodedata.unidata_version}); do not edit by hand.",
    "//! Regenerate: python scripts/gen_unicode_tables.py src/unicode_tables.rs",
    "",
    emit("LETTER_RANGES", letter, r"Inclusive code point ranges of `\p{L}` (Lu, Ll, Lt, Lm, Lo)."),
    "",
    emit("NUMBER_RANGES", number, r"Inclusive code point ranges of `\p{N}` (Nd, Nl, No)."),
    "",
    emit("MARK_RANGES", mark, r"Inclusive code point ranges of `\p{M}` (Mn, Mc, Me)."),
    "",
    emit("UPPER_RANGES", upper, r"Inclusive code point ranges of `\p{Lu}` and `\p{Lt}`."),
    "",
    emit("LOWER_RANGES", lower, r"Inclusive code point ranges of `\p{Ll}`."),
    "",
]
open(sys.argv[1], "w", encoding="utf-8", newline="\n").write("\n".join(src))
print("unicode", unicodedata.unidata_version, "letters", len(letter), "numbers", len(number), "marks", len(mark), "upper", len(upper), "lower", len(lower))
