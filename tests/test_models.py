"""Model discovery, profile selection and download integrity without internet or GPU."""

import hashlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import models


class Discovery(unittest.TestCase):
    def test_shards(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for kind in ("qwen3", "gemma", "llama"):
                self.assertTrue(models.family({"model_type": kind}).lower().startswith(kind[:-1]))
            (d / "config.json").write_text('{"model_type":"qwen3"}')
            (d / "tokenizer.json").write_text("{}")
            a, b = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
            (d / a).write_bytes(b"1")
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": a, "b": b}}))
            with self.assertRaises(ValueError):
                models.inspect_model(str(d / a))
            (d / b).write_bytes(b"2")
            self.assertEqual(models.inspect_model(str(d / b))[1], d)
            for item in ("base.gguf", "base.strata", "adapter_model.safetensors"):
                with self.assertRaises(ValueError):
                    models.inspect_model(str(d / item))
            self.assertLess(models.recommend("llm", 8)["length"], models.recommend("llm", 24)["length"])

    def test_download(self):
        data = {"model.safetensors": b"test", "config.json": b"{}", "tokenizer.json": b"{}"}
        files = {
            k: {"size": len(v), "lfs": {"sha256": hashlib.sha256(v).hexdigest()}} for k, v in data.items()
        }
        info = ("demo/model", "a" * 40, files, sum(map(len, data.values())))
        stop = threading.Event()
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(
                models, "urlopen", side_effect=lambda url, timeout: io.BytesIO(data[url.split("/")[-1]])
            ),
        ):
            root = Path(td)

            def run():
                return models.download(info, stop, lambda *_: None, root)

            stop.set()
            with self.assertRaises(InterruptedError):
                run()
            stop.clear()
            data["model.safetensors"] = b"oops"
            with self.assertRaises(OSError):
                run()
            self.assertEqual(list(root.iterdir()), [])
            data["model.safetensors"] = b"test"
            self.assertTrue((run() / "config.json").is_file())


if __name__ == "__main__":
    unittest.main()
