import struct
import sys
import unittest
from pathlib import Path
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/tools'))
from replay_ycx81_744 import validate_body


def wrap(body):
    header = bytearray(64)
    header[:4] = b'Z8M1'
    struct.pack_into('<II', header, 16, len(body), zlib.crc32(body))
    return bytes(header) + body


class ReplayAdmissionTest(unittest.TestCase):
    def test_non_parameter_changes_rejected_even_with_valid_container_crc(self):
        original = b'prefix--weight--tail'
        spans = [(8, 14, {}, 'weight')]
        accepted = b'prefix--123456--tail'
        loaded, proof = validate_body(wrap(accepted), original, spans)
        self.assertEqual(loaded, accepted)
        self.assertEqual(proof['changed_parameter_bytes'], 6)
        for body in (b'PREFIX--123456--tail', b'prefix--123456--TAIL'):
            with self.assertRaises(ValueError):
                validate_body(wrap(body), original, spans)

    def test_body_crc_mismatch_fails_before_admission(self):
        original = b'prefix--weight--tail'
        bad = wrap(original)[:-1] + b'X'
        with self.assertRaisesRegex(ValueError, 'CRC'):
            validate_body(bad, original, [(8, 14, {}, 'weight')])
