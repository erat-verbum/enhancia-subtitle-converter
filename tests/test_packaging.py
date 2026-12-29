"""Regression checks for reproducible packaging and container build invariants."""
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class PackagingTests(unittest.TestCase):
    def test_requirements_are_fully_pinned_and_use_headless_opencv(self):
        lines = [
            line.strip()
            for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertTrue(lines)
        names = []
        for line in lines:
            self.assertRegex(
                line,
                r"^[A-Za-z0-9][A-Za-z0-9._-]*==[^\s;]+$",
                f"unpinned or malformed requirement: {line!r}",
            )
            names.append(line.split("==", 1)[0].lower().replace("_", "-"))
        self.assertEqual(len(names), len(set(names)), "duplicate requirement pins")
        self.assertIn("opencv-python-headless", names)
        self.assertNotIn("opencv-python", names)
        self.assertIn("setuptools", names)

    def test_dockerfile_uses_prebuilt_llama_binary_and_headless_install(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("--no-deps -r /tmp/requirements.txt", dockerfile)
        self.assertIn("wamerican", dockerfile)
        self.assertIn("offline_dictionary", dockerfile)
        self.assertNotIn("--upgrade pip", dockerfile)
        self.assertNotIn('LD_LIBRARY_PATH="/app/tools/llama.cpp"', dockerfile)
        self.assertIn("libfontconfig1", dockerfile)
        self.assertIn("libgomp1", dockerfile)
        self.assertIn("FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}", dockerfile)
        self.assertNotIn("AS llama-builder", dockerfile)
        self.assertNotIn("cmake --build", dockerfile)
        self.assertNotIn("git clone", dockerfile)
        self.assertIn("/etc/ld.so.conf.d/llama.conf", dockerfile)
        self.assertIn("ldconfig", dockerfile)
        self.assertIn("ctypes.CDLL", dockerfile)
        self.assertRegex(dockerfile, r"ARG LLAMA_CPP_TAG=[0-9A-Za-z._-]+")
        self.assertRegex(dockerfile, r"ARG LLAMA_CUDA_SERIES=[0-9.]+")
        self.assertIn(
            "llama-${LLAMA_CPP_TAG}-bin-ubuntu-cuda-${LLAMA_CUDA_SERIES}-x64.tar.gz",
            dockerfile,
        )
        self.assertRegex(dockerfile, r"ARG MODEL_REVISION=[0-9a-f]{40}")
        self.assertRegex(dockerfile, r"ARG SECONV_TAG=v\d+\.\d+\.\d+")
        self.assertRegex(dockerfile, r"ARG RAPIDOCR_MODEL_TAG=v\d+\.\d+\.\d+")

    def test_workflows_publish_platform_and_latest_rules(self):
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        release = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        self.assertIn("platforms: linux/amd64", ci)
        self.assertIn("push: false", ci)
        self.assertIn("platforms: linux/amd64", release)
        self.assertIn("packages: write", release)
        self.assertIn("flavor: latest=false", release)
        self.assertIn("github.event.release.prerelease == false", release)

    def test_no_local_developer_paths_in_sources(self):
        candidates = [
            ROOT / "Dockerfile",
            ROOT / "README.md",
            ROOT / "AGENTS.md",
            ROOT / "REQUIREMENTS.md",
            ROOT / "requirements.txt",
            ROOT / ".dockerignore",
            ROOT / ".gitignore",
            ROOT / "LICENSE",
            ROOT / "tests/fixtures/README.md",
        ]
        for directory in ("enhancia_subtitle_converter", "tests"):
            for suffix in ("*.py", "*.yml", "*.yaml"):
                candidates.extend((ROOT / directory).rglob(suffix))
        for path in candidates:
            if (
                not path.is_file()
                or "fixtures/" in str(path)
                or path.resolve() == Path(__file__).resolve()
            ):
                continue
            text = path.read_text(encoding="utf-8")
            for needle in ("/home/", "/Users/", "C:\\Users\\"):
                self.assertNotIn(
                    needle, text, f"developer-specific path {needle!r} in {path}"
                )

    def test_license_is_mit(self):
        license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", license_text)
        self.assertIn("Permission is hereby granted, free of charge", license_text)
        self.assertIn("THE SOFTWARE IS PROVIDED \"AS IS\"", license_text)

    def test_dockerignore_excludes_local_development_assets(self):
        ignored = {
            line.strip()
            for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        for path in ("tools", "tests", "work", "out", "data", "state"):
            self.assertIn(path, ignored)


if __name__ == "__main__":
    unittest.main()
