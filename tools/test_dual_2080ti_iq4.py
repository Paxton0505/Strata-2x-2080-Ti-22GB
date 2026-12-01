import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dual_2080ti_iq4 import profile


class Dual2080TiIQ4Test(unittest.TestCase):
    def setUp(self):
        self.base = {
            "exe": "component:strata-engine",
            "model_name": "qwen3.8-flash-next-unsloth-ud-iq4_xs-v31",
            "args": ["--native", "/model", "--spec", "4"],
            "args_written": ["--native", "/model", "--spec", "4"],
            "user_args": ["--spec", "3"],
            "gpu": [0, 1],
            "gpu_roles": {"0": "main", "1": "helper"},
            "layer_split": "auto",
            "parallel": 2,
            "env": {"STRATA_HC_Q8": "1"},
        }

    def test_baseline_preserves_settings(self):
        out = profile(self.base, Path("/engine"))
        self.assertEqual(out, {**self.base, "exe": "/engine"})

    def test_peer_selects_layout_without_mutating_base(self):
        out = profile(self.base, Path("/engine"), True, True)
        self.assertEqual(out["args"][-4:], ["--peer-device", "1", "--peer-reserve-mib", "1200"])
        self.assertEqual(out["args_written"][-4:], ["--peer-device", "1", "--peer-reserve-mib", "1200"])
        self.assertEqual(out["user_args"], ["--spec", "3"])
        self.assertNotIn("layer_split", out)
        self.assertNotIn("gpu_roles", out)
        self.assertEqual(out["parallel"], 1)
        self.assertEqual(out["env"]["STRATA_ADAPT_PREFILL"], "1")
        self.assertNotIn("STRATA_PF_PEER_OWN", out["env"])
        self.assertEqual(self.base["parallel"], 2)

    def test_peer_baseline_does_not_enable_tuning(self):
        out = profile(self.base, Path("/engine"), True)
        self.assertEqual(out["env"], self.base["env"])
        with self.assertRaises(ValueError):
            profile(self.base, Path("/engine"), False, True)

    def test_rejects_other_model_or_explicit_layout(self):
        with self.assertRaises(ValueError):
            profile({**self.base, "model_name": "iq3"}, Path("/engine"), True)
        with self.assertRaises(ValueError):
            profile({**self.base, "user_args": ["--peer-device", "1"]}, Path("/engine"), True)

    def test_cli_writes_new_profile_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            target = root / "peer.json"
            source.write_text(json.dumps(self.base), encoding="utf-8")
            command = [sys.executable, str(Path(__file__).with_name("dual_2080ti_iq4.py")),
                       "--base", str(source), "--engine", sys.executable,
                       "--output", str(target), "--peer", "--tune"]
            subprocess.run(command, check=True, capture_output=True)
            result = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(result["log"], str(root / "peer.json.log"))
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
