"""Tests for job submission validation, output resolution and track selection."""
import tempfile
import unittest
from pathlib import Path

from enhancia_subtitle_converter import converter
from enhancia_subtitle_converter.errors import ValidationError
from enhancia_subtitle_converter.jobspec import (
    JobOptions,
    resolve_submission,
)
from tests.support import make_config, make_mkv


class JobSpecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root, default_workers=6)
        self.mkv = make_mkv(self.config, "Movie Name.mkv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_defaults_and_parameter_echo(self):
        payload = {"input": str(self.mkv)}
        resolved = resolve_submission(payload, self.config)
        self.assertEqual(resolved.parameters, payload)
        self.assertEqual(
            resolved.output_path, Path(self.config.output_dir) / "Movie Name - Text Subs.mkv"
        )
        self.assertEqual(
            resolved.srt_dir,
            Path(self.config.output_dir) / "Movie Name - Text Subs_srts",
        )
        self.assertEqual(resolved.options, JobOptions(workers=6))

    def test_options_and_custom_output(self):
        payload = {
            "input": str(self.mkv),
            "output": str(Path(self.config.output_dir) / "custom.mkv"),
            "options": {
                "langs": ["ENG", "spa"],
                "tracks": [2, 3],
                "all_languages": True,
                "keep_non_western": True,
                "save_srts": True,
                "no_mux": False,
                "no_nocr_italics": True,
                "no_consensus": True,
                "workers": 3,
            },
        }
        resolved = resolve_submission(payload, self.config)
        self.assertEqual(resolved.output_path.name, "custom.mkv")
        self.assertEqual(resolved.srt_dir.name, "custom_srts")
        self.assertEqual(resolved.options.langs, ("eng", "spa"))
        self.assertEqual(resolved.options.tracks, (2, 3))
        self.assertTrue(resolved.options.all_languages)
        self.assertTrue(resolved.options.keep_non_western)
        self.assertTrue(resolved.options.save_srts)
        self.assertTrue(resolved.options.no_nocr_italics)
        self.assertTrue(resolved.options.no_consensus)
        self.assertEqual(resolved.options.workers, 3)

    def test_rejects_invalid_payload_fields(self):
        bad_payloads = [
            None,
            [],
            {},
            {"input": str(self.mkv), "unknown": 1},
            {"input": "relative/movie.mkv"},
            {"input": str(Path(self.config.input_dir) / "missing.mkv")},
            {"input": str(self.mkv), "options": []},
            {"input": str(self.mkv), "options": {"unknown": True}},
            {"input": str(self.mkv), "options": {"langs": "eng"}},
            {"input": str(self.mkv), "options": {"langs": [""]}},
            {"input": str(self.mkv), "options": {"tracks": ["2"]}},
            {"input": str(self.mkv), "options": {"tracks": [True]}},
            {"input": str(self.mkv), "options": {"tracks": [0]}},
            {"input": str(self.mkv), "options": {"workers": 0}},
            {"input": str(self.mkv), "options": {"workers": 2.5}},
            {"input": str(self.mkv), "options": {"workers": True}},
            {"input": str(self.mkv), "options": {"no_mux": 1}},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    resolve_submission(payload, self.config)

    def test_rejects_input_outside_root_non_mkv_and_output_outside_root(self):
        outside = self.root / "outside.mkv"
        outside.write_bytes(b"x")
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(outside)}, self.config)

        txt = Path(self.config.input_dir) / "movie.txt"
        txt.write_text("x")
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(txt)}, self.config)

        for output in (
            str(self.root / "elsewhere.mkv"),
            str(self.config.output_dir),
            "relative.mkv",
        ):
            with self.subTest(output=output):
                with self.assertRaises(ValidationError):
                    resolve_submission(
                        {"input": str(self.mkv), "output": output}, self.config
                    )

        # Symlinks must not escape the input/output roots.
        link = Path(self.config.input_dir) / "escape.mkv"
        link.symlink_to(outside)
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(link)}, self.config)
        out_link = Path(self.config.output_dir) / "escape.mkv"
        out_link.symlink_to(self.root / "target.mkv")
        with self.assertRaises(ValidationError):
            resolve_submission(
                {"input": str(self.mkv), "output": str(out_link)}, self.config
            )

    def test_rejects_existing_outputs_only_when_requested(self):
        existing = Path(self.config.output_dir) / "Movie Name - Text Subs.mkv"
        existing.write_bytes(b"x")
        with self.assertRaises(ValidationError):
            resolve_submission({"input": str(self.mkv)}, self.config)

        no_mux_payload = {"input": str(self.mkv), "options": {"no_mux": True}}
        # no_mux does not create the MKV path, so its existence is irrelevant.
        resolve_submission(no_mux_payload, self.config)
        srt_dir = Path(self.config.output_dir) / "Movie Name - Text Subs_srts"
        srt_dir.mkdir()
        with self.assertRaises(ValidationError):
            resolve_submission(no_mux_payload, self.config)

        save_payload = {"input": str(self.mkv), "options": {"save_srts": True}}
        with self.assertRaises(ValidationError):
            resolve_submission(save_payload, self.config)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tracks = [
            {"id": 0, "type": "video", "codec": "AVC", "properties": {"language": "und"}},
            {
                "id": 1,
                "type": "subtitles",
                "codec": "SubRip/SRT",
                "properties": {"language": "eng"},
            },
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
                "properties": {"language": "spa"},
            },
            {
                "id": 4,
                "type": "subtitles",
                "codec": "VobSub",
                "properties": {"language": "hin"},
            },
            {
                "id": 5,
                "type": "subtitles",
                "codec": "VobSub",
                "properties": {"language": "ell"},
            },
        ]
        self.info = {"tracks": self.tracks}

    def ids(self, options):
        return [t["id"] for t in converter._select_tracks(self.tracks, options)]

    def test_default_selects_western_vobsub_only(self):
        self.assertEqual(self.ids(JobOptions()), [2, 3, 5])
        self.assertEqual(self.ids(JobOptions(all_languages=True)), [2, 3, 4, 5])

    def test_explicit_tracks_and_langs_override_western_default(self):
        self.assertEqual(self.ids(JobOptions(tracks=(4,))), [4])
        self.assertEqual(self.ids(JobOptions(langs=("hin",))), [4])
        self.assertEqual(self.ids(JobOptions(langs=("eng", "spa"))), [2, 3])
        self.assertEqual(
            self.ids(JobOptions(tracks=(2, 3), langs=("spa",))),
            [3],
        )

    def test_drop_non_western_subtitles_unless_kept_or_selected(self):
        selected = {2, 3, 5}
        self.assertEqual(
            converter._non_western_drop_ids(self.info, JobOptions(), selected), [4]
        )
        # The non-VobSub track 1 is a Western SRT track, so it is not dropped.
        self.assertEqual(
            converter._non_western_drop_ids(
                self.info, JobOptions(keep_non_western=True), selected
            ),
            [],
        )
        self.assertEqual(
            converter._non_western_drop_ids(
                self.info, JobOptions(), selected | {4}
            ),
            [],
        )

    def test_latin_script_languages_and_und_are_default_western(self):
        tracks = [
            {
                "id": idx,
                "type": "subtitles",
                "codec": "VobSub",
                "properties": {"language": lang},
            }
            for idx, lang in enumerate(
                ("pol", "cat", "ces", "hun", "hrv", "eus", "ell", "und", "hin"),
                start=1,
            )
        ]
        selected = converter._select_tracks(tracks, JobOptions())
        self.assertEqual([t["id"] for t in selected], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(
            converter._non_western_drop_ids({"tracks": tracks}, JobOptions(), {t["id"] for t in selected}),
            [9],
        )
        self.assertEqual(
            converter._replacement_track_name({"properties": {"language": "pol"}}),
            "Polish",
        )
        self.assertEqual(
            converter._replacement_track_name({"properties": {"language": "und"}}),
            "Undetermined",
        )
        self.assertEqual(converter._iso_code("pol"), "pl")
        self.assertIn("pl", converter.LATIN_ITALIC_ISO)
        self.assertIn("eu", converter.LATIN_ITALIC_ISO)
        self.assertNotIn("el", converter.LATIN_ITALIC_ISO)

    def test_assign_images_to_entries_handles_skipped_and_duplicate_starts(self):
        expected = [(1000, 0), (2000, 0), (2000, 0), (4000, 0)]
        images = [(1001, 1500, b"a"), (2000, 2500, b"b"), (2000, 2501, b"c")]
        image_map, missing = converter._assign_images_to_entries(images, expected)
        self.assertEqual(sorted(image_map), [0, 1, 2])
        self.assertEqual(missing, [3])
        self.assertEqual(converter._assign_images_to_entries([], expected), ({}, [0, 1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
