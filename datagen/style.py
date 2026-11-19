"""Maax writing style post-pass (PERSONA.md: mostly no accents and no apostrophes in <think>/<say>)."""
import unicodedata

KEEP_ACCENTS = 0.12   # share of lines left as written (a few accents are fine, like a real player)


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def maax_style(body, rng):
    """Return the line body, usually without accents and apostrophes. Deterministic for a given rng state."""
    if rng.random() < KEEP_ACCENTS:
        return body
    s = strip_accents(body).replace("’", "'").replace("'", "")
    return " ".join(s.split())
