import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from research.ipa import parse_ipa


class IpaTests(unittest.TestCase):
    def test_normalizes_canonical_forms_without_flattening_elements(self):
        precomposed = parse_ipa("[t͡sãmʲ]")
        decomposed = parse_ipa("[t͡sãmʲ]")
        self.assertEqual(precomposed, decomposed)
        self.assertEqual(precomposed[1], "narrow")
        self.assertEqual([item.text for item in precomposed[2]], ["t͡s", "ã", "mʲ"])
        self.assertEqual(precomposed[2][0].bases, ("t", "s"))
        self.assertEqual(parse_ipa("/ˈma/")[2][0].stress, "ˈ")

    def test_rejects_detached_modifier_and_dangling_tie(self):
        for value in ("[̃a]", "[t͡]", "[ˈ a]", "[a/]"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_ipa(value)


@unittest.skipUnless(os.environ.get("PHONORA_E0_DEVICE"), "Требуются веса Toucan и PHONORA_E0_DEVICE")
class ToucanIntegrationTest(unittest.TestCase):
    def test_articulatory_input_with_duration_override_writes_real_wav(self):
        import numpy as np
        from scipy.io import wavfile

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            process = subprocess.run([
                sys.executable, "-X", "utf8", "-m", "research.e0", "single",
                "--engine", "toucan", "--device", os.environ["PHONORA_E0_DEVICE"],
                "--mode", "ipa", "--input", "[mʲal]", "--control", "duration", "--factor", "1.2",
                "--span", "0:1", "--output", str(output),
            ], capture_output=True, encoding="utf-8", timeout=120)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            record = json.loads((output / "single.json").read_text(encoding="utf-8"))
            self.assertEqual(record["case"]["input"], "[mʲal]")
            internal = record["segments"][0]["internal"]
            self.assertEqual(internal["selected_rows"], [1])
            self.assertEqual(internal["duration_frames"], internal["requested_curves"]["duration"])
            rate, audio = wavfile.read(output / "single.wav")
            self.assertEqual(rate, 24000)
            self.assertEqual(len(audio), record["metrics"]["samples"])
            self.assertTrue(np.isfinite(audio).all())
            self.assertGreater(float(np.max(np.abs(audio))), 0.001)
