"""Tests for resumable conversion pipeline and atomic mux publishing."""
import contextlib
import dataclasses
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from enhancia_subtitle_converter import converter
from enhancia_subtitle_converter.control import JobControl
from enhancia_subtitle_converter.store import JobStore
from tests.support import make_config, make_mkv, require_media_deps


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
        (work / "02_eng.extracted").write_text("ok\n")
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

    def test_suspend_saves_cue_checkpoint_and_resume_skips_completed_cues(self):
        job_id = "job_suspend_resume"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        control = JobControl()
        ocr_calls = []

        def fake_ocr(url, png, prompt_tpl, lang_code, lang_name, model=converter.MODEL_NAME):
            ocr_calls.append(png)
            if png == b"first":
                control.request_suspend()
                return {"text": "Hello first", "issues": [], "error": ""}
            return {"text": "Hello second", "issues": [], "error": ""}

        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "suspend_out.mkv"),
            "options": {"no_mux": True, "workers": 1},
        }
        images = [(1000, 1500, b"first"), (2000, 2500, b"second")]
        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], [(1000, 0), (2000, 0)])), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=images), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(converter, "_ocr_image", side_effect=fake_ocr):
            outcome = converter.run_conversion(
                job_id, parameters, self.config, control, lambda p, e: None
            )
            self.assertEqual(outcome, converter.RunOutcome.STOPPED)
            checkpoint = converter.read_json(
                Path(self.config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
            )
            self.assertEqual(
                sorted(checkpoint["tracks"]["2"]["cues"]), ["0"]
            )
            self.assertEqual(ocr_calls, [b"first"])

            outcome = converter.run_conversion(
                job_id, parameters, self.config, JobControl(), lambda p, e: None
            )
            self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
            self.assertEqual(ocr_calls, [b"first", b"second"])
            srt_dir = Path(self.config.output_dir) / "suspend_out_srts"
            self.assertTrue((srt_dir / "02_eng.srt").is_file())

    def test_stop_before_fallback_on_later_track_returns_stopped(self):
        info = {
            "tracks": [
                {
                    "id": 2,
                    "type": "subtitles",
                    "codec": "VobSub",
                    "properties": {"language": "eng"},
                },
                {
                    "id": 3,
                    "type": "subtitles",
                    "codec": "VobSub",
                    "properties": {"language": "fra"},
                },
            ]
        }
        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "fallback_out.mkv"),
            "options": {
                "no_mux": True,
                "no_nocr_italics": True,
                "no_consensus": True,
                "workers": 1,
            },
        }
        for action in ("pause", "suspend"):
            with self.subTest(action=action):
                job_id = f"job_stop_fallback_{action}"
                work = Path(self.config.state_dir) / "work" / job_id
                work.mkdir(parents=True)
                for name in ("02_eng", "03_fra"):
                    (work / f"{name}.idx").write_text("", encoding="latin-1")
                    (work / f"{name}.sub").write_bytes(b"")
                    (work / f"{name}.extracted").write_text("ok\n")
                control = JobControl()
                requested = (
                    control.request_pause
                    if action == "pause"
                    else control.request_suspend
                )
                ocr_calls = []

                def fake_ocr(
                    url, png, prompt_tpl, lang_code, lang_name, model=converter.MODEL_NAME
                ):
                    ocr_calls.append(png)
                    return {"text": "First cue", "issues": [], "error": ""}

                def read_idx(idx_path):
                    if "02_eng" in idx_path:
                        return [], [(1000, 0)]
                    return [], [(2000, 0)]

                def read_images(idx_path, sub_path):
                    if "02_eng" in idx_path:
                        return [(1000, 1500, b"first")]
                    requested()
                    return []

                with mock.patch.object(converter, "mkvmerge_json", return_value=info), \
                        mock.patch.object(
                            converter, "_read_idx_entries", side_effect=read_idx
                        ), \
                        mock.patch.object(
                            converter, "_read_vobsub_images", side_effect=read_images
                        ), \
                        mock.patch.object(converter, "_model_server", self._fake_model_server), \
                        mock.patch.object(converter, "_ocr_image", side_effect=fake_ocr), \
                        mock.patch.object(converter, "_recognize_seconv") as fallback:
                    outcome = converter.run_conversion(
                        job_id, parameters, self.config, control, lambda p, e: None
                    )
                self.assertEqual(outcome, converter.RunOutcome.STOPPED)
                self.assertEqual(ocr_calls, [b"first"])
                fallback.assert_not_called()
                checkpoint = converter.read_json(
                    Path(self.config.state_dir)
                    / "checkpoints"
                    / job_id
                    / "checkpoint.json"
                )
                self.assertEqual(sorted(checkpoint["tracks"]["2"]["cues"]), ["0"])
                self.assertEqual(checkpoint["tracks"]["3"]["cues"], {})

    def test_default_mux_publishes_only_mkv_and_cleans_nothing_itself(self):
        job_id = "job_default_output"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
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

    def test_verification_unknown_word_focused_reread_updates_srt(self):
        lexicon_path = self.root / "words.txt"
        lexicon_path.write_text(
            "a\nfire\nburning\nout\nof\ncontrol\n", encoding="utf-8"
        )
        config = dataclasses.replace(
            self.config, offline_dictionary=lexicon_path
        )
        job_id = "job_verify_reread"
        work = Path(config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        parameters = {
            "input": str(self.mkv),
            "output": str(Path(config.output_dir) / "reread.mkv"),
            "options": {"no_mux": True, "workers": 1},
        }
        prompts = []

        def fake_ocr(
            url, png, prompt_tpl, lang_code, lang_name, model=converter.MODEL_NAME
        ):
            prompts.append(prompt_tpl)
            if prompt_tpl == converter.REVIEW_PROMPT:
                text = "a fire burning out of control"
            else:
                text = "a fire buning out of control"
            return {"text": text, "issues": [], "error": ""}

        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(
                    converter,
                    "_read_idx_entries",
                    return_value=([], [(1000, 0)]),
                ), \
                mock.patch.object(
                    converter,
                    "_read_vobsub_images",
                    return_value=[(1000, 1500, b"cue")],
                ), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(converter, "_ocr_image", side_effect=fake_ocr):
            outcome = converter.run_conversion(
                job_id, parameters, config, JobControl(), lambda p, e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1], converter.REVIEW_PROMPT)
        srt = (
            Path(config.output_dir) / "reread_srts" / "02_eng.srt"
        ).read_text(encoding="utf-8")
        self.assertIn("a fire burning out of control", srt)
        checkpoint = converter.read_json(
            Path(config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
        )
        cue = checkpoint["tracks"]["2"]["cues"]["0"]
        self.assertEqual(cue["text"], "a fire burning out of control")
        self.assertTrue(
            any(
                flag["resolution"] == "targeted_reread"
                for flag in cue["review"]
            )
        )

    def test_verification_bitmap_punctuation_updates_srt_and_checkpoint(self):
        require_media_deps(self)
        with open(
            Path(__file__).resolve().parent
            / "fixtures"
            / "verification_bitmap_cases.json",
            encoding="utf-8",
        ) as fh:
            case = json.load(fh)[0]
        png = (
            Path(__file__).resolve().parent
            / "fixtures"
            / "bitmaps"
            / case["image"]
        ).read_bytes()
        job_id = "job_verify_bitmap"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "bitmap.mkv"),
            "options": {"no_mux": True, "workers": 1},
        }
        ocr_calls = []

        def fake_ocr(*args, **kwargs):
            ocr_calls.append(args[1])
            return {"text": "Daddy. look.", "issues": [], "error": ""}

        nocr = {1000: ["Daddy, look."]}
        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(
                    converter,
                    "_read_idx_entries",
                    return_value=([], [(1000, 0)]),
                ), \
                mock.patch.object(
                    converter,
                    "_read_vobsub_images",
                    return_value=[(1000, 1500, png)],
                ), \
                mock.patch.object(converter, "_nocr_cues", return_value=nocr), \
                mock.patch.object(
                    converter, "_rapidocr_cues", return_value={}
                ), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(converter, "_ocr_image", side_effect=fake_ocr):
            outcome = converter.run_conversion(
                job_id, parameters, self.config, JobControl(), lambda p, e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        self.assertEqual(ocr_calls, [png])
        srt = (
            Path(self.config.output_dir) / "bitmap_srts" / "02_eng.srt"
        ).read_text(encoding="utf-8")
        self.assertIn("Daddy, look.", srt)
        checkpoint = converter.read_json(
            Path(self.config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
        )
        cue = checkpoint["tracks"]["2"]["cues"]["0"]
        self.assertEqual(cue["text"], "Daddy, look.")
        self.assertTrue(
            any(
                flag["resolution"] == "bitmap_punctuation"
                for flag in cue["review"]
            )
        )

    def test_zero_cue_track_produces_empty_srt_without_model_startup(self):
        job_id = "job_zero_cues"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "empty.mkv"),
            "options": {
                "tracks": [2],
                "workers": 1,
                "no_consensus": True,
                "no_nocr_italics": True,
            },
        }
        final_mkv = Path(self.config.output_dir) / "empty.mkv"
        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], [])), \
                mock.patch.object(
                    converter, "_read_vobsub_images", side_effect=AssertionError("no images")
                ), \
                mock.patch.object(
                    converter, "_model_server", side_effect=AssertionError("no model")
                ), \
                mock.patch.object(
                    converter, "mux_movie", return_value={"out": str(final_mkv)}
                ) as mux:
            outcome = converter.run_conversion(
                job_id, parameters, self.config, JobControl(), lambda p, e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        srt = work / "srts" / "02_eng.srt"
        self.assertTrue(srt.is_file())
        self.assertEqual(srt.read_text(encoding="utf-8"), "")
        mux.assert_called_once()
        self.assertEqual(mux.call_args.args[3][0]["track_id"], 2)

    def test_pause_drains_inflight_workers_and_checkpoints_every_completed_cue(self):
        job_id = "job_pause_parallel"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        control = JobControl()
        lock = threading.Lock()
        ocr_calls = []

        def fake_ocr(url, png, prompt_tpl, lang_code, lang_name, model=converter.MODEL_NAME):
            with lock:
                ocr_calls.append(png)
            if png == b"cue-0":
                control.request_pause()
                return {"text": "Cue zero", "issues": [], "error": ""}
            time.sleep(0.05)
            return {"text": f"Text {png.decode()}", "issues": [], "error": ""}

        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "parallel.mkv"),
            "options": {"no_mux": True, "workers": 4},
        }
        images = [
            (1000 + i * 1000, 1500 + i * 1000, f"cue-{i}".encode())
            for i in range(4)
        ]
        expected = [(1000 + i * 1000, 0) for i in range(4)]
        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], expected)), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=images), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(converter, "_ocr_image", side_effect=fake_ocr):
            outcome = converter.run_conversion(
                job_id, parameters, self.config, control, lambda p, e: None
            )
            self.assertEqual(outcome, converter.RunOutcome.STOPPED)
            checkpoint = converter.read_json(
                Path(self.config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
            )
            self.assertEqual(sorted(checkpoint["tracks"]["2"]["cues"]), ["0", "1", "2", "3"])
            self.assertEqual(len(ocr_calls), 4)

            resumed = converter.run_conversion(
                job_id, parameters, self.config, JobControl(), lambda p, e: None
            )
            self.assertEqual(resumed, converter.RunOutcome.COMPLETED)
            self.assertEqual(len(ocr_calls), 4)
            srt_text = (
                Path(self.config.output_dir) / "parallel_srts" / "02_eng.srt"
            ).read_text(encoding="utf-8")
            self.assertIn("Cue zero", srt_text)
            self.assertIn("Text cue-3", srt_text)

    def test_interrupted_extraction_requires_completion_marker(self):
        job_id = "job_partial_extract"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text(
            "timestamp: 00:00:01:000, filepos: 000000000\n", encoding="latin-1"
        )
        (work / "02_eng.sub").write_bytes(b"partial")
        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "partial.mkv"),
            "options": {"no_mux": True, "workers": 1},
        }
        commands = []

        def fake_run(cmd, control=None, **kwargs):
            commands.append(cmd)
            self.assertEqual(cmd[0], self.config.mkvextract_bin)
            self.assertEqual(cmd[2], "tracks")
            prefix = Path(cmd[3].split(":", 1)[1])
            prefix.write_text(
                "timestamp: 00:00:01:000, filepos: 000000000\n"
                "timestamp: 00:00:02:000, filepos: 000001000\n",
                encoding="latin-1",
            )
            prefix.with_suffix(".sub").write_bytes(b"full-sub")
            return mock.Mock(returncode=0, stdout=b"", stderr=b"")

        images = [(1000, 1500, b"one"), (2000, 2500, b"two")]
        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=images), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(
                    converter,
                    "_ocr_image",
                    side_effect=lambda *a, **k: {
                        "text": "Recovered",
                        "issues": [],
                        "error": "",
                    },
                ), \
                mock.patch.object(converter, "_run_tool", side_effect=fake_run):
            outcome = converter.run_conversion(
                job_id, parameters, self.config, JobControl(), lambda p, e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        self.assertEqual(len(commands), 1)
        self.assertTrue((work / "02_eng.extracted").is_file())
        self.assertEqual((work / "02_eng.sub").read_bytes(), b"full-sub")
        srt_text = (
            Path(self.config.output_dir) / "partial_srts" / "02_eng.srt"
        ).read_text(encoding="utf-8")
        self.assertEqual(srt_text.count("Recovered"), 2)

    def test_unresolved_ocr_issue_fails_instead_of_dropping_cue(self):
        job_id = "job_bad_cue"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "bad.mkv"),
            "options": {"no_mux": True, "workers": 1},
        }
        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], [(1000, 0)])), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=[(1000, 1500, b"cue")]), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(
                    converter,
                    "_ocr_image",
                    return_value={"text": "", "issues": ["request_error"], "error": "down"},
                ):
            with self.assertRaisesRegex(RuntimeError, "unresolved OCR"):
                converter.run_conversion(
                    job_id, parameters, self.config, JobControl(), lambda p, e: None
                )
        checkpoint = converter.read_json(
            Path(self.config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
        )
        self.assertEqual(checkpoint["tracks"]["2"]["cues"], {})

    def test_corrupt_checkpoint_is_replaced_and_job_resumes(self):
        job_id = "job_corrupt_checkpoint"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        checkpoint_path = (
            Path(self.config.state_dir) / "checkpoints" / job_id / "checkpoint.json"
        )
        checkpoint_path.parent.mkdir(parents=True)
        checkpoint_path.write_text("{truncated", encoding="utf-8")
        parameters = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "corrupt.mkv"),
            "options": {"no_mux": True, "workers": 1},
        }
        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], [(1000, 0)])), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=[(1000, 1500, b"cue")]), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(
                    converter,
                    "_ocr_image",
                    return_value={"text": "Recovered", "issues": [], "error": ""},
                ):
            outcome = converter.run_conversion(
                job_id, parameters, self.config, JobControl(), lambda p, e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.COMPLETED)
        self.assertEqual(
            converter.read_json(checkpoint_path)["tracks"]["2"]["cues"]["0"]["text"],
            "Recovered",
        )

    def test_no_mux_stop_after_srt_publication_removes_partial_output(self):
        job_id = "job_no_mux_stop"
        work = Path(self.config.state_dir) / "work" / job_id
        work.mkdir(parents=True)
        (work / "02_eng.idx").write_text("", encoding="latin-1")
        (work / "02_eng.sub").write_bytes(b"")
        (work / "02_eng.extracted").write_text("ok\n")
        control = JobControl()
        parameters = {
            "input": str(self.mkv),
            "options": {"no_mux": True, "workers": 1},
        }
        destination = Path(self.config.output_dir) / "movie - Text Subs_srts"
        original_publish = converter._publish_srt_dir

        def publish_then_pause(src, dest):
            original_publish(src, dest)
            control.request_pause()

        with mock.patch.object(converter, "mkvmerge_json", return_value=self.info), \
                mock.patch.object(converter, "_read_idx_entries", return_value=([], [(1000, 0)])), \
                mock.patch.object(converter, "_read_vobsub_images", return_value=[(1000, 1500, b"cue")]), \
                mock.patch.object(converter, "_nocr_cues", return_value={}), \
                mock.patch.object(converter, "_rapidocr_cues", return_value={}), \
                mock.patch.object(converter, "_model_server", self._fake_model_server), \
                mock.patch.object(
                    converter,
                    "_ocr_image",
                    return_value={"text": "Hello", "issues": [], "error": ""},
                ), \
                mock.patch.object(
                    converter, "_publish_srt_dir", side_effect=publish_then_pause
                ):
            outcome = converter.run_conversion(
                job_id, parameters, self.config, control, lambda p, e: None
            )
        self.assertEqual(outcome, converter.RunOutcome.STOPPED)
        self.assertFalse(destination.exists())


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

        processes.clear()
        control = JobControl()
        control.request_pause()
        with mock.patch.object(converter.subprocess, "Popen", FakeProc), \
                mock.patch.object(converter, "_health", return_value=False):
            with self.assertRaises(converter._StopConversion):
                with converter._model_server(
                    config, self.root / "work", 3, control
                ):
                    pass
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

    def test_mux_verification_ignores_track_renumbering_after_drop(self):
        input_info = {
            "tracks": [
                {
                    "id": 0,
                    "type": "video",
                    "codec": "AVC",
                    "properties": {"language": "und", "number": 0},
                },
                {
                    "id": 1,
                    "type": "subtitles",
                    "codec": "VobSub",
                    "properties": {
                        "language": "eng",
                        "track_name": "English",
                        "default_track": True,
                        "forced_track": False,
                        "number": 2,
                    },
                },
                {
                    "id": 2,
                    "type": "subtitles",
                    "codec": "VobSub",
                    "properties": {
                        "language": "hin",
                        "default_track": False,
                        "forced_track": False,
                        "number": 3,
                    },
                },
                {
                    "id": 3,
                    "type": "subtitles",
                    "codec": "SubRip",
                    "properties": {
                        "language": "fra",
                        "track_name": "French",
                        "default_track": False,
                        "forced_track": False,
                        "number": 4,
                    },
                },
            ]
        }
        output_info = {
            "tracks": [
                {
                    "id": 0,
                    "type": "video",
                    "codec": "AVC",
                    "properties": {"language": "und", "number": 0},
                },
                {
                    "id": 1,
                    "type": "subtitles",
                    "codec": "SubRip",
                    "properties": {
                        "language": "eng",
                        "track_name": "English",
                        "default_track": True,
                        "forced_track": False,
                        "number": 1,
                    },
                },
                {
                    "id": 2,
                    "type": "subtitles",
                    "codec": "SubRip",
                    "properties": {
                        "language": "fra",
                        "track_name": "French",
                        "default_track": False,
                        "forced_track": False,
                        "number": 3,
                    },
                },
            ]
        }

        def fake_info(path, config):
            return output_info if str(path).endswith(".tmp") else input_info

        with mock.patch.object(converter, "mkvmerge_json", side_effect=fake_info), \
                mock.patch.object(converter.subprocess, "run", side_effect=self._fake_run) as run:
            result = converter.mux_movie(
                self.config,
                "movie",
                self.src,
                [{"track_id": 1, "lang": "eng", "srt": str(self.srt)}],
                self.output,
                drop_ids={2},
            )
        self.assertFalse(result["warnings"])
        self.assertTrue(self.output.is_file())
        cmd = run.call_args.args[0]
        self.assertIn("3", cmd)

    def test_publish_srt_dir_refuses_existing_directory(self):
        work = self.root / "work"
        work.mkdir()
        (work / "02_eng.srt").write_text("x", encoding="utf-8")
        dest = Path(self.config.output_dir) / "out_srts"
        converter._publish_srt_dir(work, dest)
        self.assertEqual((dest / "02_eng.srt").read_text(), "x")
        with self.assertRaises(FileExistsError):
            converter._publish_srt_dir(work, dest)

    def test_nocr_cues_parses_numeric_dialogue_and_cleans_temp_dir(self):
        seconv = self.root / "tools" / "seconv" / "seconv"
        seconv.parent.mkdir(parents=True)
        seconv.write_text("#!/bin/sh\n", encoding="utf-8")
        nocr_db = self.root / "Latin.nocr"
        nocr_db.write_text("db", encoding="utf-8")
        config = dataclasses.replace(
            self.config, seconv_bin=seconv, nocr_db=nocr_db
        )
        work = self.root / "nocr-work"
        work.mkdir()
        idx = self.root / "track.idx"
        idx.write_bytes(b"idx")
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            folder = next(
                arg.split(":", 1)[1]
                for arg in cmd
                if arg.startswith("--output-folder:")
            )
            Path(folder, "track.srt").write_text(
                "1\n00:00:01,000 --> 00:00:02,000\n42\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nHello\n",
                encoding="utf-8",
            )
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(converter.subprocess, "run", side_effect=fake_run):
            got = converter._nocr_cues(str(idx), str(work), config)
        self.assertEqual(got, {1000: ["42"], 3000: ["Hello"]})
        self.assertIn("--ocr-engine:nocr", captured["cmd"])
        self.assertIn(f"--ocr-db:{nocr_db}", captured["cmd"])
        self.assertEqual(list(work.iterdir()), [])

        def failing_run(cmd, **kwargs):
            raise converter.subprocess.CalledProcessError(1, cmd)

        with mock.patch.object(converter.subprocess, "run", side_effect=failing_run):
            self.assertEqual(converter._nocr_cues(str(idx), str(work), config), {})
        self.assertEqual(list(work.iterdir()), [])
        with mock.patch.object(
            converter, "_run_tool", side_effect=converter._StopConversion
        ):
            with self.assertRaises(converter._StopConversion):
                converter._nocr_cues(
                    str(idx), str(work), config, JobControl()
                )
        self.assertEqual(list(work.iterdir()), [])

    def test_run_tool_stop_terminates_spawned_process(self):
        control = JobControl()
        timer = threading.Timer(0.15, control.request_pause)
        timer.start()
        started = time.monotonic()
        try:
            with self.assertRaises(converter._StopConversion):
                converter._run_tool(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    control,
                    capture_output=True,
                    text=True,
                )
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - started, 5.0)

    def test_recognize_seconv_builds_command_cleans_temp_and_reports_errors(self):
        seconv = self.root / "tools" / "seconv" / "seconv"
        seconv.parent.mkdir(parents=True)
        seconv.write_text("#!/bin/sh\n", encoding="utf-8")
        config = dataclasses.replace(self.config, seconv_bin=seconv)
        work = self.root / "seconv-work"
        work.mkdir()
        idx = self.root / "track.idx"
        idx.write_bytes(b"idx")
        prompt = self.root / "prompt.txt"
        prompt.write_text("Prompt", encoding="utf-8")
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            folder = next(
                arg.split(":", 1)[1]
                for arg in cmd
                if arg.startswith("--output-folder:")
            )
            Path(folder, "track.srt").write_text(
                "1\n00:00:01,000 --> 00:00:02,000\nRecovered <i>line</i>\n",
                encoding="utf-8",
            )
            return mock.Mock(returncode=0, stdout=b"", stderr=b"")

        with mock.patch.object(converter.subprocess, "run", side_effect=fake_run):
            out = converter._recognize_seconv(
                str(idx),
                config,
                config.model_server_url,
                str(prompt),
                "en",
                "English",
                converter.MODEL_NAME,
                str(work),
            )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["start"], 1000)
        self.assertEqual(out[0]["text"], "Recovered <i>line</i>")
        self.assertIn("--ocr-engine:llamacpp", captured["cmd"])
        self.assertIn(f"--ocr-prompt:{prompt}", captured["cmd"])
        self.assertEqual(list(work.iterdir()), [])

        def empty_run(cmd, **kwargs):
            return mock.Mock(returncode=0, stdout=b"", stderr=b"")

        with mock.patch.object(converter.subprocess, "run", side_effect=empty_run):
            with self.assertRaisesRegex(RuntimeError, "produced 0 SRT"):
                converter._recognize_seconv(
                    str(idx),
                    config,
                    config.model_server_url,
                    str(prompt),
                    "en",
                    "English",
                    converter.MODEL_NAME,
                    str(work),
                )
        self.assertEqual(list(work.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
