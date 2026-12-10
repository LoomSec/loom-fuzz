"""Unit tests for `loom_synth.sample_mainnet_rl` zero-leakage quarantine enforcement."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from loom_synth.sample_mainnet_rl import (
    QuarantineIndex,
    normalize_address,
    normalize_codehash,
)


class SampleMainnetRlTests(unittest.TestCase):
    def test_normalize_address_and_codehash(self) -> None:
        raw_addr = "AABBCCDDEEFF00112233445566778899AABBCCDD"
        self.assertEqual(
            normalize_address(raw_addr),
            "0xaabbccddeeff00112233445566778899aabbccdd",
        )
        self.assertIsNone(normalize_address("0x1234"))

        ch = "ab" * 32
        self.assertEqual(normalize_codehash(ch), "0x" + ch)
        self.assertEqual(normalize_codehash(f"/tmp/lep_cache/{ch}.lep"), "0x" + ch)
        self.assertIsNone(normalize_codehash("not_a_hash"))

    def test_quarantine_blocks_direct_deployer_codehash_and_1hop_peer(self) -> None:
        victim = "0x1111111111111111111111111111111111111111"
        deployer = "0x2222222222222222222222222222222222222222"
        clean_addr = "0x3333333333333333333333333333333333333333"
        bad_ch = "0x" + "cd" * 32

        with tempfile.TemporaryDirectory() as tmp:
            q_file = Path(tmp) / "gt.json"
            q_file.write_text(
                json.dumps(
                    {
                        "addresses": [victim],
                        "deployers": [deployer],
                        "codehashes": [bad_ch],
                    }
                ),
                encoding="utf-8",
            )
            q = QuarantineIndex.from_paths([q_file])

            self.assertIsNone(q.check_candidate({"address": clean_addr}))
            self.assertIsNotNone(q.check_candidate({"address": victim}))
            self.assertIsNotNone(q.check_candidate({"address": clean_addr, "deployer": deployer}))
            self.assertIsNotNone(q.check_candidate({"address": clean_addr, "codehash": bad_ch}))
            self.assertIsNotNone(
                q.check_candidate({"address": clean_addr, "peers": [{"address": victim}]})
            )
            self.assertIsNotNone(
                q.check_exported_graph(
                    {"contracts": [{"id": 0, "address": clean_addr, "codehash": bad_ch}]}
                )
            )
            self.assertIsNone(
                q.check_exported_graph(
                    {"contracts": [{"id": 0, "address": clean_addr, "codehash": "0x" + "11" * 32}]}
                )
            )


if __name__ == "__main__":
    unittest.main()
