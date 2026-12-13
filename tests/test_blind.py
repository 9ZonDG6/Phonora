import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.blind import RESULTS, ROUND, build, read


class ListeningPackTests(unittest.TestCase):
    def test_blind_pack_matches_originals_and_keeps_key_private(self):
        import numpy as np
        import soundfile as sf

        with TemporaryDirectory() as temp:
            pack = Path(temp)
            sources = [RESULTS / "toucan-cuda", RESULTS / "kokoro-cuda", ROUND / "qwen-hybrid"]
            build(pack, sources)
            public = pack / "public"
            cases = read(public / "index.json")
            key = read(pack / "key.json")
            self.assertEqual([len(c["variants"]) for c in cases], [3] * 5 + [2, 2])
            self.assertEqual(len(key["omissions"]), 2)
            self.assertEqual(list(public.glob("*.json")), [public / "index.json"])
            for source in sources:
                self.assertNotIn(source.name, json.dumps(cases))
            for case in cases:
                levels = []
                for variant in case["variants"]:
                    clip = variant["id"]
                    entry = key["mapping"][clip]
                    audio, rate = sf.read(public / f"{clip}.wav")
                    raw, original_rate = sf.read(entry["wav"], dtype="float32")
                    if entry["sample_slice"]:
                        raw = raw[slice(*entry["sample_slice"])]
                    self.assertEqual(rate, original_rate)
                    self.assertEqual(len(raw), len(audio))
                    self.assertLess(np.max(np.abs(audio)), 1.0)
                    levels.append(np.sqrt(np.mean(audio ** 2)))
                self.assertLess(max(levels) - min(levels), 0.00001)
            with self.assertRaises(FileExistsError):
                build(pack, sources)

    def test_existing_scores_are_never_attached_to_a_new_draw(self):
        with TemporaryDirectory() as temp:
            pack = Path(temp)
            (pack / "scores.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                build(pack, [RESULTS / "toucan-cuda", RESULTS / "kokoro-cuda"])
            self.assertFalse((pack / "public").exists())
