"""Record what the real Dynamic Prompts draws, for ``tests/test_wildcards_equivalence.py``.

Run it with a Python that has ``dynamicprompts`` 0.31.0 installed -- the version the
sd-dynamic-prompts extension pins -- in a venv of its own, isolated::

    python -m venv dpvenv && dpvenv/bin/pip install dynamicprompts==0.31.0
    dpvenv/bin/python -I tools/make_wildcards_fixture.py tests/fixtures/wildcards_dp031.json

It builds a small wildcard folder in a temporary place (the files are written into
the fixture too, byte for byte), draws every template below for a run of seeds the
way sd-dynamic-prompts drives the library -- a wildcard manager that drops repeats
and sorts, a random generator given one seed a picture -- and writes what came out.
Nothing of this extension is imported: the fixture is the library's word alone, and
the test asks :class:`mc_wildcards.Library` to say the same.

Templates holding a comment are marked: the library deletes a comment's words
itself, and this engine leaves them for Forge's *Remove Comments from Prompts*, so
the test compares those after Forge's own removal.
"""

from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path

import dynamicprompts
from dynamicprompts.generators import RandomPromptGenerator
from dynamicprompts.wildcards import WildcardManager

VERSION = "0.31.0"

# The folder: name -> text, or bytes where the bytes are the point.
FILES = {
    "color.txt": "red\nblue\n# a comment line\n\n  green  \nblue\nteal\nAmber\n__shade__ violet\n",
    "shade.txt": b"light\r\ndark\r\npale\r\n",
    "bom.txt": "﻿zeta\nalpha\nbeta\n".encode("utf-8"),
    "bad.txt": b"ok\n\xff\xfebroken\nfine\n",
    "animal.txt": "cat\ndog\nfox\nowl\nhare\n__animal__ friend\n",
    "weather.txt": "rain\nsnow\nfog\nsun\nsun\nsun\nstorm\n",
    "hair/style.txt": "braids\nbob\npixie cut\nlong wavy\n",
    "hair/colour.txt": "auburn\nblack\n__color__ dyed\n",
    "deep/er/kangles.txt": "from above\nfrom below\nside on\nhead on\n",
    "people/names.txt": "Ada\nGrace\nAlan\nEdsger\nBarbara\n",
    "people/jobs.txt": "painter\nbaker\npilot\n",
    "scene/full.txt": "a __people/jobs__ named __people/names__ in the __weather__\n"
                      "__animal__ under a __color__ sky\n",
    "unicode.txt": "café\nnaïve\n東京\nZürich\n",
    "spaces.txt": "   lead\ntrail   \n\tboth\t\n",
    ".hidden/secret.txt": "nope\n",
}

TEMPLATES = [
    ("a __animal__", False),
    ("a __animal__ with __hair/style__ hair", False),
    ("portrait, __color__ eyes, __color__ dress, __animal__ ears", False),
    ("__kangles__, __bom__", False),
    ("__hair/*__ hair, __*le__", False),
    ("__missing__ and __animal__", False),
    ("__secret__ __bad__", False),
    ("x __ y __ z __animal__", False),
    ("___animal__ and __hair\\style__ and __/hair//style/__", False),
    ("__weather__ over __people/names__, __people/jobs__", False),
    ("__scene/full__", False),
    ("__people/*__ and __names__", False),
    ("masterpiece, (__color__:1.2) hair, <lora:sketch:0.8>, [__animal__:__weather__:0.5]", False),
    ("__unicode__ __spaces__ end", False),
    ("__hair/colour__, __hair/colour__, __hair/colour__", False),
    ("no wildcard here at all", False),
    ("a cat # __animal__ never\n__color__ after", True),
    ("__animal__// gone __color__\n__shade__", True),
    ("__animal__ // gone too __color__\n__shade__", True),
    ("__animal__/* __color__ */__shade__ x /* __color__ */ y", True),
    ("  // first line __color__\n# second __color__\n__shade__", True),
]

SEEDS = [0, 1, 7, 42, 1234, 3053790551, 4294967293, 99999]
PICTURES = 3


def build(root: Path) -> list:
    written = []
    for name, content in FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        path.write_bytes(data)
        entry = {"path": name}
        try:
            text = data.decode("utf-8")
            clean = "\r" not in text and not text.startswith("﻿")
        except UnicodeDecodeError:
            clean = False
        if clean:
            entry["text"] = text
        else:
            entry["base64"] = base64.b64encode(data).decode("ascii")
        written.append(entry)
    return written


def draw(root: Path, template: str, seed: int, count: int) -> list:
    """As sd-dynamic-prompts 2.x draws with its settings at their defaults: repeats
    dropped and the values sorted, no shuffle, one seed a picture."""
    manager = WildcardManager(root)
    manager.dedup_wildcards = True
    manager.sort_wildcards = True
    manager.shuffle_wildcards = False
    generator = RandomPromptGenerator(manager, seed=seed)
    return generator.generate(template, count, seeds=[seed + i for i in range(count)])


def main(argv: list) -> int:
    if dynamicprompts.__version__ != VERSION:
        print(f"dynamicprompts {VERSION} is needed; this is {dynamicprompts.__version__}")
        return 2
    if len(argv) != 2:
        print(__doc__)
        return 2
    root = Path(tempfile.mkdtemp(prefix="wildcards-fixture-"))
    files = build(root)
    cases = []
    for template, comments in TEMPLATES:
        for seed in SEEDS:
            cases.append({"template": template, "seed": seed, "count": PICTURES,
                          "comments": comments, "prompts": draw(root, template, seed, PICTURES)})
    fixture = {
        "library": f"dynamicprompts {VERSION}",
        "drawn_as": "sd-dynamic-prompts 2.x at its defaults: repeats dropped, values sorted, "
                    "no shuffle, picture i from random seed + i",
        "files": files,
        "cases": cases,
    }
    Path(argv[1]).write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
    print(f"{sum(len(case['prompts']) for case in cases)} prompts from {len(cases)} draws "
          f"written")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
