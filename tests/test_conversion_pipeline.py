"""Tests for resumable conversion pipeline and atomic mux publishing."""
import contextlib
import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from enhancia_subtitle_converter import converter
from enhancia_subtitle_converter.control import JobControl
from enhancia_subtitle_converter.store import JobStore
from tests.support import make_config, make_mkv


class ConversionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.mkv = make_mkv(self.config)
        self.info = {
            "tracks": [
                {"id": 0, "type": "video", "codec": "AVC", "properties": {"language": "und"}},
                {
                    "id": 2,
                    "type": "subtitles",
                    "codec": "VobSub",
                    "properties": {
                        "language": "eng",
                        "track_name": "English",
                        "default_track": True,
                        "forced_track": False,
                    },
                },
            ]
        }

    def tearDown(self):
        self.tmp.cleanup()

    @contextlib.contextmanager
    def _fake_model_server(self, *_args, **_kwargs):
        yield

    def test_pause_saves_cue_checkpoint_and_resume_skips_completed_cues(self):
        job_id = "job_pause_resume"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        control = JobControl()
        ocr_calls = []

        def fake_ocr(url, png, prompt_tpl, lang_code, lang_name, model=converter.MODEL_NAME):
            ocr_calls.append(png)
            if png == b"first":
                control.request_pause()
                return {"text": "Hello first", "issues": [], "error": ""}
            return {"text": "Hello second", "issues": [], "error": ""}

        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "out.mkv"),
            "options": {"no_mux": True, "workers": 1},
        }
        images = [(1000, 1500, b"first"), (2000, 2500, b"second")]
        progress = []

        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], [(1000, 0), (2000, 0)])), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=images), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(converter, "_ocr_image", side_effect=fake_ocr):
            outcome = converter.run_conversion(
                job_id, parameters, self.config, control, lambda p, e: progress.append((p, e))
            )
            self.assertEqual(outcome, converter.RunOutcome.STOPPED)
            checkpoint = converter.read_json(
                Path(self.config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
            )
            track_state = checkpoint["tracks"]["2"]
            self.assertEqual(sorted(track_state["cues"]), ["0"])
            self.assertEqual(track_state["cues"]["0"]["text"], "Hello first")
            self.assertTrue((work / "srts" / "02_eng.srt").exists())
            self.assertFalse((Path(self.config.output_dir) / "out_srts").exists())
            self.assertEqual(ocr_calls, [b"first"])
            self.assertTrue(progress)

            resume_control = JobControl()
            outcome = converter.run_conversion(
                job_id, parameters, self.config, resume_control, lambda p, e: None
            )
            self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
            self.assertEqual(ocr_calls, [b"first", b"second"])
            srt_dir = Path(self.config.output_dir) / "out_srts"
            self.assertTrue((srt_dir / "02_eng.srt").is_file())
            srt_text = (srt_dir / "02_eng.srt").read_text(encoding="utf-8")
            self.assertIn("Hello first", srt_text)
            self.assertIn("Hello second", srt_text)
            self.assertIn("00:00:01,000 --> 00:00:01,500", srt_text)
            self.assertIn("00:00:02,000 --> 00:00:02,500", srt_text)

    def test_default_mux_publishes_only_mkv_and_cleans_nothing_itself(self):
        job_id = "job_default_output"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        parameters = {"input": str(self.mkv), "options": {"workers": 1}}
        images = [(1000, 1500, b"cue")]
        final_mkv = Path(self.config.output_dir) / "movie - Text Subs.mkv"

        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], [(1000, 0)])), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=images), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(
                    converter,
                    "_ocr_image",
                    return_value={"text": "Hello", "issues": [], "error": ""},
                ), \
                mock.patch.object(converter, "mux_movie", return_value={"out": str(final_mkv)}) as mux:
            outcome = converter.run_conversion(
                job_id, parameters, self.config, JobControl(), lambda p, e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        mux.assert_called_once()
        self.assertEqual(mux.call_args.args[3][0]["track_id"], 2)
        self.assertEqual(len(mux.call_args.args[3]), 1)
        self.assertFalse((Path(self.config.output_dir) / "movie - Text Subs_srts").exists())
        self.assertTrue((work / "srts" / "02_eng.srt").exists())


class MuxMovieTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.src = make_mkv(self.config)
        self.srt = self.root / "track.srt"
        self.srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
        self.output = Path(self.config.output_dir) / "out.mkv"
        self.input_info = {
            "tracks": [
                {"id": 0, "type": "video", "codec": "AVC", "properties": {"language": "und"}},
                {
                    "id": 2,
                    "type": "subtitles",
                    "codec": "VobSub",
                    "properties": {
                        "language": "eng",
                        "track_name": "English",
                        "default_track": True,
                        "forced_track": False,
                    },
                },
                {
                    "id": 3,
                    "type": "subtitles",
                    "codec": "VobSub",
                    "properties": {"language": "hin", "default_track": False, "forced_track": False},
                },
            ]
        }
        self.output_info = {
            "tracks": [
                {"id": 0, "type": "video", "codec": "AVC", "properties": {"language": "und"}},
                {
                    "id": 1,
                    "type": "subtitles",
                    "codec": "SubRip",
                    "properties": {
                        "language": "eng",
                        "track_name": "English",
                        "default_track": True,
                        "forced_track": False,
                    },
                },
            ]
        }

    def tearDown(self):
        self.tmp.cleanup()

    def _fake_run(self, cmd, capture_output, text):
        assert self.config.mkvmerge_bin in cmd[0]
        if "-J" in cmd:
            raise AssertionError("JSON calls use mkvmerge_json patch")
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(b"muxed")
        return mock.Mock(returncode=0, stderr="", stdout="")

    def test_mux_replaces_track_preserves_metadata_drops_nonwestern_and_publishes(self):
        def fake_info(path, config):
            return self.output_info if str(path).endswith(".tmp") else self.input_info

        with mock.patch.object(converter, "mkvmerge_json", side_effect=fake_info), \
                mock.patch.object(converter.subprocess, "run", side_effect=self._fake_run) as run:
            result = converter.mux_movie(
                self.config,
                "movie",
                self.src,
                [{"track_id": 2, "lang": "eng", "srt": str(self.srt)}],
                self.output,
                drop_ids={3},
            )
        self.assertFalse(result["warnings"])
        self.assertEqual(self.output.read_bytes(), b"muxed")
        cmd = run.call_args.args[0]
        self.assertIn("--no-subtitles", cmd)
        self.assertIn("--language", cmd)
        self.assertIn("0:eng", cmd)
        self.assertIn("--track-name", cmd)
        self.assertIn("0:English", cmd)
        self.assertIn("--default-track-flag", cmd)
        self.assertIn("--forced-display-flag", cmd)
        self.assertEqual(list(Path(self.config.output_dir).iterdir()), [self.output])

        # Never overwrite an existing output.
        with mock.patch.object(converter, "mkvmerge_json", side_effect=fake_info), \
                mock.patch.object(converter.subprocess, "run", side_effect=self._fake_run):
            with self.assertRaises(FileExistsError):
                converter.mux_movie(
                    self.config,
                    "movie",
                    self.src,
                    [{"track_id": 2, "lang": "eng", "srt": str(self.srt)}],
                    self.output,
                    drop_ids={3},
                )
        self.assertEqual(self.output.read_bytes(), b"muxed")

    def test_mux_stop_requested_before_publish_removes_temp_file(self):
        control = JobControl()
        control.request_pause()

        def fake_info(path, config):
            return self.output_info if str(path).endswith(".tmp") else self.input_info

        with mock.patch.object(converter, "mkvmerge_json", side_effect=fake_info), \
                mock.patch.object(converter.subprocess, "run", side_effect=self._fake_run):
            with self.assertRaises(converter._StopConversion):
                converter.mux_movie(
                    self.config,
                    "movie",
                    self.src,
                    [{"track_id": 2, "lang": "eng", "srt": str(self.srt)}],
                    self.output,
                    drop_ids={3},
                    control=control,
                )
        self.assertFalse(self.output.exists())
        self.assertEqual(list(Path(self.config.output_dir).iterdir()), [])

    def test_model_server_is_loopback_only_and_always_stopped(self):
        llama = self.root / "llama-server"
        model = self.root / "model.gguf"
        mmproj = self.root / "mmproj.gguf"
        for path in (llama, model, mmproj):
            path.write_bytes(b"x")
        config = dataclasses.replace(
            self.config,
            llama_server_bin=llama,
            model_path=model,
            mmproj_path=mmproj,
        )
        processes = []

        class FakeProc:
            def __init__(self, *args, **kwargs):
                self.args = args[0]
                self.returncode = None
                self.terminated = False
                self.killed = False
                processes.append(self)

            def poll(self):
                return self.returncode

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.killed = True
                self.returncode = -9

            def wait(self, timeout=None):
                return self.returncode

        with mock.patch.object(converter.subprocess, "Popen", FakeProc), \
                mock.patch.object(converter, "_health", return_value=True):
            with converter._model_server(config, self.root / "work", 3):
                pass
        self.assertEqual(len(processes), 1)
        self.assertTrue(processes[0].terminated)
        cmd = processes[0].args
        self.assertIn("--host", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertEqual(cmd[cmd.index("--port") + 1], str(config.model_server_port))
        self.assertEqual(cmd[cmd.index("-np") + 1], "3")

        processes.clear()
        with mock.patch.object(converter.subprocess, "Popen", FakeProc), \
                mock.patch.object(converter, "_health", return_value=True):
            with self.assertRaises(RuntimeError):
                with converter._model_server(config, self.root / "work", 3):
                    raise RuntimeError("job failed")
        self.assertTrue(processes[0].terminated)

    def test_rapidocr_uses_baked_model_directory_and_disables_downloads(self):
        pgsrip = self.root / "pgsrip"
        pgsrip.write_text("#!/bin/sh\n", encoding="utf-8")
        config = dataclasses.replace(
            self.config,
            pgsrip_bin=pgsrip,
            rapidocr_dir=self.root / "rapidocr-models",
        )
        work = self.root / "work"
        work.mkdir()
        idx = work / "track.idx"
        sub = work / "track.sub"
        idx.write_bytes(b"idx")
        sub.write_bytes(b"sub")
        captured = {}

        def fake_run(cmd, capture_output, text):
            captured["cmd"] = cmd
            out_dir = Path(cmd[cmd.index("rip") + 1]).parent
            (out_dir / "track.srt").write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nHello\n", encoding="utf-8"
            )
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(converter.subprocess, "run", side_effect=fake_run):
            got = converter._rapidocr_cues(str(idx), str(sub), str(work), config)
        self.assertEqual(got, {1000: ["Hello"]})
        cmd = captured["cmd"]
        self.assertIn("--rapidocr-dir", cmd)
        self.assertEqual(
            cmd[cmd.index("--rapidocr-dir") + 1], str(config.rapidocr_dir)
        )
        self.assertIn("--no-rapidocr-download", cmd)

    def test_publish_srt_dir_refuses_existing_directory(self):
        work = self.root / "work"
        work.mkdir()
        (work / "02_eng.srt").write_text("x", encoding="utf-8")
        dest = Path(self.config.output_dir) / "out_srts"
        converter._publish_srt_dir(work, dest)
        self.assertEqual((dest / "02_eng.srt").read_text(), "x")
        with self.assertRaises(FileExistsError):
            converter._publish_srt_dir(work, dest)


if __name__ == "__main__":
    unittest.main()
