"""Tests for the instance-image build in repos/HGM/polyglot/docker_build.py.

HGM runs several evaluations at once (threads), and two of them can be the same task. When the task's
image did not exist yet, upstream let both build it: both copied the task repo into the same build
folder, and the later copy failed on git's read-only object files ("Permission denied"), so the task
was scored as failed. build_container() now builds one instance image at a time, and build_image()
removes a copy left by an earlier build first.

docker_build.py imports docker, so the two functions are executed on their own here, with stubs.
Run from the instrumentation directory:  python -m unittest discover -s tests -v
"""

import logging
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import unittest
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
HGM = os.path.join(HERE, "..", "..", "repos", "HGM")
DOCKER_BUILD = os.path.join(HGM, "polyglot", "docker_build.py")


def load_function(path, name):
    """the source of one top-level function (the modules import docker, so they are not imported here)"""
    with open(path) as f:
        src = f.read()
    m = re.search(rf"^def {name}\(.*?(?=^(?![\s)])|\Z)", src, re.S | re.M)
    return m.group(0)
FUTURE = "from __future__ import annotations\n"


class BuildImageError(Exception):
    def __init__(self, image_name, message, logger):
        super().__init__(f"{image_name}: {message}")


def make_repo(root):
    """a task repo with a read-only file, as in .git/objects"""
    os.makedirs(os.path.join(root, "task", ".git", "objects"))
    for name in ("solution.py", os.path.join(".git", "objects", "ab12")):
        with open(os.path.join(root, "task", name), "w") as f:
            f.write("x" * 1000)
    os.chmod(os.path.join(root, "task", ".git", "objects", "ab12"), 0o444)


@unittest.skipUnless(os.path.exists(DOCKER_BUILD), "HGM repo not present")
@unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can overwrite read-only files")
class TestBuildLock(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        make_repo(self.dir)
        self.cwd = os.getcwd()
        os.chdir(self.dir)             # the harness passes the task repo as a relative path
        self.logger = logging.getLogger("test_build_lock")
        self.logger.addHandler(logging.NullHandler())
        self.logger.propagate = False

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.dir, ignore_errors=True)

    def namespace(self, **extra):
        docker = mock.MagicMock()
        docker.errors.BuildError = type("BuildError", (Exception,), {})
        ns = {"docker": docker, "logging": logging, "shutil": shutil, "threading": threading,
              "traceback": traceback, "Path": Path, "BuildImageError": BuildImageError,
              "ansi_escape": re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]"),
              "setup_logger": lambda *a, **k: self.logger, "close_logger": lambda logger: None,
              "_BUILD_LOCKS": {},
              "_BUILD_LOCKS_GUARD": threading.Lock(), "MAP_REPO_VERSION_TO_SPECS": {"python": {}},
              "remove_image": mock.MagicMock(), "cleanup_container": mock.MagicMock()}
        ns.update(extra)
        return ns

    def test_a_second_build_in_the_same_folder_works(self):
        ns = self.namespace()
        exec(FUTURE + load_function(DOCKER_BUILD, "build_image"), ns)
        client = mock.MagicMock()
        client.api.build.return_value = []
        for _ in range(2):             # the second one finds the copy of the first
            ns["build_image"](image_name="img", setup_scripts={}, dockerfile="FROM x", platform="p",
                              client=client, build_dir=Path("build"), repo="task")
        self.assertTrue(os.path.exists(os.path.join("build", "task", "solution.py")))
        self.assertTrue(os.path.exists(os.path.join("task", "solution.py")))      # the source is kept

    def test_one_build_per_image_at_a_time(self):
        built, running, most, errors = set(), {}, {}, []
        guard = threading.Lock()

        def build_instance_image(test_spec, client, logger, nocache):
            key = test_spec.instance_image_key
            with guard:
                running[key] = running.get(key, 0) + 1
                most[key] = max(most.get(key, 0), running[key])
            try:
                if key not in built:   # as upstream: build only when the image does not exist
                    shutil.copytree("task", os.path.join("build", key, "task"), dirs_exist_ok=True)
                    time.sleep(0.05)
                    built.add(key)
            finally:
                with guard:
                    running[key] -= 1

        ns = self.namespace(build_instance_image=build_instance_image)
        exec(FUTURE + load_function(DOCKER_BUILD, "build_container"), ns)
        n = 8
        start = threading.Barrier(2 * n)

        def worker(key):
            spec = mock.MagicMock(instance_image_key=key, instance_id="python__task")
            start.wait()
            try:
                ns["build_container"](spec, mock.MagicMock(), "run", self.logger, False)
            except Exception as e:
                errors.append(repr(e))

        threads = [threading.Thread(target=worker, args=(key,)) for key in ("img-a", "img-b") for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(most, {"img-a": 1, "img-b": 1})


if __name__ == "__main__":
    unittest.main()
