"""Force UTF-8 on stdout/stderr.

The authoring machine's console codepage is cp1254 (Windows, Turkish locale). Any script
that prints a non-ASCII character -- and most of ours do, because the tables use arrows,
multiplication signs and identity symbols -- dies with UnicodeEncodeError partway through
its output. That failure mode is worse than it sounds: it kills the script *after* it has
done the work and printed some of the answer, so a run looks like it produced a partial
result rather than none.

Import for the side effect, before anything prints:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    import utf8_stdout  # noqa: F401

`errors="replace"` rather than "strict": a mangled glyph in a console dump is a cosmetic
problem, an aborted script is not. Anything that must be exact goes to a JSON artefact, not
to stdout.
"""

from __future__ import annotations

import io
import sys

for _name in ("stdout", "stderr"):
    _s = getattr(sys, _name, None)
    if _s is not None and getattr(_s, "encoding", "").lower() not in ("utf-8", "utf8"):
        try:
            setattr(sys, _name, io.TextIOWrapper(_s.buffer, encoding="utf-8",
                                                 errors="replace", line_buffering=True))
        except (AttributeError, ValueError):
            pass    # already wrapped, or not a real stream (pytest capture, notebooks)
