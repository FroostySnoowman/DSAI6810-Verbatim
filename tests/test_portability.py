"""Everything in src/ has to parse on whatever Python the Modal images run.

This repo is pinned to 3.14 and the images are older, and in assignment 11 I
shipped `except A, B:` without parentheses, which 3.14 accepts and 3.12 calls a
SyntaxError. Ruff, pytest and a local import all passed it. The only thing that
noticed was the deploy, by failing.

There are two images here now on two different versions, so the check takes the
oldest one it can find.
"""

import ast
import pathlib
import re

GPU = pathlib.Path("gpu")
SRC = pathlib.Path("src")


def image_versions():
    found = []
    for app in sorted(GPU.glob("*.py")):
        text = app.read_text(encoding="utf-8")
        for match in re.finditer(r'(?:add_)?python(?:_version)?="(\d+)\.(\d+)"', text):
            found.append((int(match.group(1)), int(match.group(2)), app.name))
    return found


def test_every_gpu_app_pins_a_python_version():
    # An unpinned image is a version that changes under you, which is the same
    # failure with a longer fuse.
    pinned = {name for _, _, name in image_versions()}
    assert pinned == {app.name for app in GPU.glob("*.py")}


def test_src_parses_on_the_oldest_image_python():
    versions = image_versions()
    assert versions, "no image python versions found in gpu/"
    oldest = min((major, minor) for major, minor, _ in versions)
    for module in sorted(SRC.glob("*.py")):
        ast.parse(module.read_text(encoding="utf-8"), feature_version=oldest)
