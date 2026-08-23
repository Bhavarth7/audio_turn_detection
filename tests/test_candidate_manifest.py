import tempfile
import unittest
from pathlib import Path

from turn_detection.manifest import sha256_file, validate_manifest, validate_records, write_jsonl


def valid_record(audio_path: Path, split: str = "train") -> dict:
    return {
        "candidate_id": f"candidate-{split}",
        "base_utterance_id": f"utterance-{split}",
        "audio_path": audio_path.name,
        "audio_sha256": sha256_file(audio_path),
        "candidate_time_ms": 1000.0,
        "turn_start_ms": 0.0,
        "label": 0,
        "language_mode": "hinglish",
        "speaker_id": f"speaker-{split}",
        "conversation_id": f"conversation-{split}",
        "synthetic": False,
        "source": "unit-test",
        "split": split,
        "supervision_type": "human_candidate",
    }


class CandidateManifestTests(unittest.TestCase):
    def test_validates_file_and_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio.bin"
            audio.write_bytes(b"fixture")
            report = validate_records([valid_record(audio)], root=root, require_audio=True)
            self.assertTrue(report["valid"], report["errors"])

    def test_rejects_invalid_label(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.bin"
            audio.write_bytes(b"fixture")
            record = valid_record(audio)
            record["label"] = 2
            report = validate_records([record], root=audio.parent)
            self.assertFalse(report["valid"])
            self.assertIn("label must be integer 0 or 1", report["errors"][0])

    def test_detects_speaker_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "audio.bin"
            audio.write_bytes(b"fixture")
            train = valid_record(audio, "train")
            test = valid_record(audio, "test")
            test["speaker_id"] = train["speaker_id"]
            report = validate_records([train, test], root=audio.parent)
            self.assertFalse(report["valid"])
            self.assertTrue(any("speaker_id crosses splits" in error for error in report["errors"]))

    def test_manifest_audio_paths_are_project_relative(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "data" / "audio.bin"
            audio.parent.mkdir()
            audio.write_bytes(b"fixture")
            manifest = root / "data" / "manifests" / "audit.jsonl"
            record = valid_record(audio)
            record["audio_path"] = "data/audio.bin"
            write_jsonl(manifest, [record])
            report = validate_manifest(manifest, require_audio=True, root=root)
            self.assertTrue(report["valid"], report["errors"])


if __name__ == "__main__":
    unittest.main()
