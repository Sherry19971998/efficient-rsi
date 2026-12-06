"""Tests for remove_patch_by_files() in repos/HGM/utils/git_utils.py and the way harness() copies a patch.

Upstream, the filter returned "\\n".join(patch.splitlines()): the final newline was dropped, and a line
was also cut at \\r, form feed, U+2028 ... A diff that ends with a new file and has no final newline is
rejected by `patch -p1` ("malformed patch"), so every task of that agent failed. In the 122B run of
2026-12-02 this happened to 23 of 44 children.
Run from the instrumentation directory:  python -m unittest discover -s tests -v
"""

import os
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HGM = os.path.join(HERE, "..", "..", "repos", "HGM")
HARNESS = os.path.join(HGM, "polyglot", "harness.py")
GIT_UTILS = os.path.join(HGM, "utils", "git_utils.py")


def load_function(path, name):
    """the source of one top-level function (the modules import docker, so they are not imported here)"""
    with open(path) as f:
        src = f.read()
    m = re.search(rf"^def {name}\(.*?(?=^(?![\s)])|\Z)", src, re.S | re.M)
    return m.group(0)


EDIT = ("diff --git a/coding_agent.py b/coding_agent.py\n--- a/coding_agent.py\n+++ b/coding_agent.py\n"
        "@@ -1 +1 @@\n-old\n+new\n")
NEW_FILE = ("diff --git a/tools/helper.py b/tools/helper.py\nnew file mode 100644\n--- /dev/null\n"
            "+++ b/tools/helper.py\n@@ -0,0 +1,2 @@\n+def helper():\n+    return 1\n")
FILTERED = ("diff --git a/polyglot/x.py b/polyglot/x.py\nnew file mode 100644\n--- /dev/null\n"
            "+++ b/polyglot/x.py\n@@ -0,0 +1 @@\n+removed by the filter\n")


@unittest.skipUnless(os.path.exists(GIT_UTILS), "HGM repo not present")
class TestPatchFilter(unittest.TestCase):
    def setUp(self):
        self.ns = {}
        exec(load_function(GIT_UTILS, "remove_patch_by_files"), self.ns)
        self.filter = self.ns["remove_patch_by_files"]
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_a_patch_with_nothing_to_remove_is_unchanged(self):
        for patch in (EDIT, NEW_FILE, EDIT + NEW_FILE, ""):
            self.assertEqual(self.filter(patch), patch)

    def test_the_result_ends_with_a_newline(self):
        self.assertEqual(self.filter(EDIT + NEW_FILE + FILTERED), EDIT + NEW_FILE)   # last block removed
        self.assertEqual(self.filter(FILTERED + EDIT + NEW_FILE), EDIT + NEW_FILE)
        self.assertEqual(self.filter((EDIT + NEW_FILE).rstrip("\n")), EDIT + NEW_FILE)
        self.assertEqual(self.filter(FILTERED), "")

    def test_only_a_newline_ends_a_line(self):
        for ch in ("\r", "\x0b", "\x0c", "\x1c", "\x85", " ", " "):
            patch = EDIT.replace("+new\n", f"+a{ch}b\n") + NEW_FILE
            self.assertEqual(self.filter(patch), patch, repr(ch))
        # a diff header inside such a line is not a block header
        patch = EDIT.replace("+new\n", "+x\rdiff --git a/polyglot/y b/polyglot/y\n") + NEW_FILE
        self.assertEqual(self.filter(patch), patch)

    @unittest.skipUnless(shutil.which("patch"), "no patch program")
    def test_a_patch_that_ends_with_a_new_file_applies(self):
        with open(os.path.join(self.dir, "coding_agent.py"), "w") as f:
            f.write("old\n")
        with open(os.path.join(self.dir, "p.diff"), "w", newline="") as f:
            f.write(self.filter(EDIT + NEW_FILE + FILTERED))
        r = subprocess.run(["patch", "-p1", "--batch", "-i", "p.diff"], cwd=self.dir,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(r.returncode, 0, r.stdout.decode(errors="replace"))
        with open(os.path.join(self.dir, "tools", "helper.py")) as f:
            self.assertEqual(f.read(), "def helper():\n    return 1\n")
        self.assertFalse(os.path.exists(os.path.join(self.dir, "polyglot")))

    @unittest.skipUnless(os.path.exists(HARNESS), "HGM repo not present")
    def test_harness_copies_the_patch_byte_for_byte(self):
        patch = (EDIT.replace("+new\n", "+a\rb\n") + NEW_FILE).encode()
        shared = os.path.join(self.dir, "model_patch.diff")
        with open(shared, "wb") as f:
            f.write(patch)
        seen = []

        def stub(model_patch_paths=None, **kwargs):
            for p in model_patch_paths:
                with open(p, "rb") as f:
                    seen.append(f.read())

        ns = {"os": os, "tempfile": tempfile, "_harness": stub, "remove_patch_by_files": self.filter}
        exec(load_function(HARNESS, "harness"), ns)
        ns["harness"](test_task_list=["t"], model_patch_paths=[shared])
        self.assertEqual(seen, [patch])


if __name__ == "__main__":
    unittest.main()
