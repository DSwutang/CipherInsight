#!/usr/bin/env python3
"""Standalone verifier for 5-round Ascon-Hash256 Strict SFS collision witnesses.

Python 3.8+, standard library only. Implements NIST SP 800-232 Table 6 S-box
directly (and cross-checks it against the official bit-sliced ANF on all 32
inputs), little-endian block absorption, 0x01 padding, and full 256-bit digest
squeezing under the NIST last-5 round constants (87 78 69 5a 4b).

Example from the 5r-ascon-hash256-sfs directory:
    python3 verification/verify_collisions.py \
        --markdown abstract_5r_ascon_hash256_sfs_practical_collision.md \
        --negative-controls
"""

import argparse
import json
from pathlib import Path
import re
import sys

MASK64 = (1 << 64) - 1
RC12 = (
    0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5,
    0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B,
)
ROT = ((19, 28), (61, 39), (1, 6), (10, 17), (7, 41))
# NIST SP 800-232 Table 6 (Ascon 5-bit S-box; x0 is MSB, x4 is LSB)
SBOX = (
    0x04, 0x0B, 0x1F, 0x14, 0x1A, 0x15, 0x09, 0x02,
    0x1B, 0x05, 0x08, 0x12, 0x1D, 0x03, 0x06, 0x1C,
    0x1E, 0x13, 0x07, 0x0E, 0x00, 0x0D, 0x11, 0x18,
    0x10, 0x0C, 0x01, 0x19, 0x16, 0x0A, 0x0F, 0x17,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def popcount(x):
    return bin(x).count("1")


def build_ddt():
    ddt = [[0] * 32 for _ in range(32)]
    for x in range(32):
        for dx in range(32):
            ddt[dx][SBOX[x] ^ SBOX[x ^ dx]] += 1
    return ddt


DDT = build_ddt()


def constants(rounds, mode):
    require(1 <= rounds <= 12, "Round count must be in 1..12")
    require(mode in ("first", "nist_last"), "Unknown round-constant convention")
    return RC12[:rounds] if mode == "first" else RC12[-rounds:]


def ror64(x, r):
    return ((x >> r) | (x << (64 - r))) & MASK64


def sbox_bitsliced(state):
    x0, x1, x2, x3, x4 = [w & MASK64 for w in state]
    x0 ^= x4
    x4 ^= x3
    x2 ^= x1
    t0 = (~x0 & MASK64) & x1
    t1 = (~x1 & MASK64) & x2
    t2 = (~x2 & MASK64) & x3
    t3 = (~x3 & MASK64) & x4
    t4 = (~x4 & MASK64) & x0
    x0 ^= t1
    x1 ^= t2
    x2 ^= t3
    x3 ^= t4
    x4 ^= t0
    x1 ^= x0
    x0 ^= x4
    x3 ^= x2
    x2 = (~x2) & MASK64
    return [x0, x1, x2, x3, x4]


def sbox_table(state):
    y = [0] * 5
    for j in range(64):
        x = sum(((state[k] >> j) & 1) << (4 - k) for k in range(5))
        v = SBOX[x]
        for k in range(5):
            y[k] |= ((v >> (4 - k)) & 1) << j
    return y


def linear_layer(state):
    return [w ^ ror64(w, a) ^ ror64(w, b) for w, (a, b) in zip(state, ROT)]


def permute(state, rounds=5, mode="nist_last"):
    s = [w & MASK64 for w in state]
    for rc in constants(rounds, mode):
        s[2] ^= rc
        s = linear_layer(sbox_table(s))
    return s


def sfs_hash(message, iv, rounds=5, mode="nist_last"):
    s = [w & MASK64 for w in iv]
    padded = message + b"\x01" + b"\x00" * ((-len(message) - 1) % 8)
    for offset in range(0, len(padded), 8):
        s[0] ^= int.from_bytes(padded[offset : offset + 8], "little")
        s = permute(s, rounds, mode)
    out = bytearray()
    for i in range(4):
        out.extend(s[0].to_bytes(8, "little"))
        if i != 3:
            s = permute(s, rounds, mode)
    return bytes(out)


def state_after_second_absorption(message, iv, mode):
    s = [w & MASK64 for w in iv]
    s[0] ^= int.from_bytes(message[:8], "little")
    s = permute(s, 5, mode)
    s[0] ^= int.from_bytes(message[8:16], "little")
    return s


def verify_round_trace(record, iv, m, mp, mode):
    s_a = [w & MASK64 for w in iv]
    s_b = [w & MASK64 for w in iv]
    s_a[0] ^= int.from_bytes(m[:8], "little")
    s_b[0] ^= int.from_bytes(mp[:8], "little")
    # Input capacity must be identical (strict SFS)
    require(s_a[1:] == s_b[1:] and s_a[0] != s_b[0], "Input difference is not rate-only")
    mask_a = s_a[0] ^ s_b[0]

    active_counts = []
    round_weights = []
    for r, rc in enumerate(constants(5, mode)):
        s_a[2] ^= rc
        s_b[2] ^= rc
        dx = [a ^ b for a, b in zip(s_a, s_b)]
        y_a = sbox_bitsliced(s_a)
        y_b = sbox_bitsliced(s_b)
        require(y_a == sbox_table(s_a) and y_b == sbox_table(s_b), "Bitsliced/table S-box mismatch")
        dy = [a ^ b for a, b in zip(y_a, y_b)]

        if r == 0:
            # Verify R0 algebraic invariant: dy0[2] == 0, dy0[1] == a, dy0[0] ^ dy0[4] == a
            require(dy[2] == 0, "R0 invariant dy0[2] == 0 failed")
            require(dy[1] == mask_a, "R0 invariant dy0[1] == a failed")
            require((dy[0] ^ dy[4]) == mask_a, "R0 invariant dy0[0]^dy0[4] == a failed")
        if r == 1:
            require(dx[2] == 0, "R1 invariant dx1[2] == 0 failed")

        act = 0
        w_sum = 0
        for j in range(64):
            a = sum(((dx[k] >> j) & 1) << (4 - k) for k in range(5))
            b = sum(((dy[k] >> j) & 1) << (4 - k) for k in range(5))
            if a != 0:
                act += 1
                c = DDT[a][b]
                require(c > 0, "Impossible DDT transition encountered")
                w_sum += 5 - (c.bit_length() - 1)
        active_counts.append(act)
        round_weights.append(w_sum)
        s_a = linear_layer(y_a)
        s_b = linear_layer(y_b)

    dq1 = [a ^ b for a, b in zip(s_a, s_b)]
    require(dq1[1:] == [0, 0, 0, 0] and dq1[0] != 0, "Post-p5 output difference is not rate-only")

    if "round_active_sboxes" in record:
        require(
            active_counts == record["round_active_sboxes"],
            f"Active S-box profile mismatch: got {active_counts}, expected {record['round_active_sboxes']}",
        )
    if "round_ddt_weights" in record:
        require(
            round_weights == record["round_ddt_weights"],
            f"Round DDT weight mismatch: got {round_weights}, expected {record['round_ddt_weights']}",
        )
    if "realized_trail_weight" in record:
        require(
            sum(round_weights) == record["realized_trail_weight"],
            "Total realized trail weight mismatch",
        )
    return active_counts, round_weights


def check_record(record, negative_controls=False):
    require(record["rounds"] == 5, "Dataset record must describe a 5-round instance")
    iv = [int(w, 16) for w in record["iv_words"]]
    require(len(iv) == 5 and all(0 <= w <= MASK64 for w in iv), "Invalid 320-bit common IV")

    m = bytes.fromhex(record["message"])
    mp = bytes.fromhex(record["message_prime"])
    digest = bytes.fromhex(record["digest"])
    mode = record["rc_mode"]

    require(len(m) == len(mp) == 16 and m != mp, "Messages must be distinct and 16 bytes long")
    require(len(digest) == 32, "Expected digest must be 256 bits (32 bytes)")

    # Cross-check optional 64-bit word representations against little-endian byte strings
    if "message_words" in record:
        mw = b"".join(int(w, 16).to_bytes(8, "little") for w in record["message_words"])
        require(mw == m, "message_words does not match little-endian message bytes")
    if "message_prime_words" in record:
        mpw = b"".join(int(w, 16).to_bytes(8, "little") for w in record["message_prime_words"])
        require(mpw == mp, "message_prime_words does not match little-endian message_prime bytes")
    if "digest_words" in record:
        dw = b"".join(int(w, 16).to_bytes(8, "little") for w in record["digest_words"])
        require(dw == digest, "digest_words does not match little-endian digest bytes")

    h = sfs_hash(m, iv, 5, mode)
    hp = sfs_hash(mp, iv, 5, mode)
    require(h == hp == digest, "Full padded 256-bit digest verification failed")

    merged_a = state_after_second_absorption(m, iv, mode)
    merged_b = state_after_second_absorption(mp, iv, mode)
    require(merged_a == merged_b, "320-bit state merge after second block failed")
    if "merged_state_after_m1" in record:
        expected_merged = [int(w, 16) for w in record["merged_state_after_m1"]]
        require(merged_a == expected_merged, "merged_state_after_m1 mismatch")

    active_counts, round_weights = verify_round_trace(record, iv, m, mp, mode)

    if negative_controls:
        other = "first" if mode == "nist_last" else "nist_last"
        require(sfs_hash(m, iv, 5, other) != sfs_hash(mp, iv, 5, other), "Other-constant control failed")
        require(sfs_hash(m, iv, 4, mode) != sfs_hash(mp, iv, 4, mode), "4-round negative control failed")
        require(sfs_hash(m, iv, 6, mode) != sfs_hash(mp, iv, 6, mode), "6-round negative control failed")
        flipped = bytes([mp[0] ^ 1]) + mp[1:]
        require(sfs_hash(flipped, iv, 5, mode) != h, "Single-bit message modification control failed")

    return h, active_counts, round_weights


def check_markdown(path, records):
    text = path.read_text(encoding="utf-8")
    witnesses = re.findall(
        r"<!-- collision:([A-Za-z0-9_-]+) -->\s*(.*?)\s*<!-- /collision:\1 -->",
        text,
        re.S,
    )
    require(len(witnesses) == 1, "Expected exactly one representative Markdown witness block")
    pair_id, body = witnesses[0]
    by_id = {record["id"]: record for record in records}
    require(pair_id in by_id, "Unknown displayed pair ID: " + pair_id)
    record = by_id[pair_id]
    fields = re.findall(
        r"<!-- field:(iv_words|message|message_prime|digest) -->\s*"
        r"```text\s*\n([0-9a-fA-F\s]+)\n```",
        body,
    )
    require(
        len(fields) == 4 and len({key for key, _ in fields}) == 4,
        "Expected four distinct complete witness code blocks (iv_words, message, message_prime, digest)",
    )
    require(
        len(re.findall(r"^```text\s*$", body, re.M)) == 4,
        "Unexpected extra text code block inside witness markers",
    )
    found = {key: re.sub(r"\s+", "", value).lower() for key, value in fields}
    expected = {
        "iv_words": "".join(record["iv_words"]).lower(),
        "message": record["message"].lower(),
        "message_prime": record["message_prime"].lower(),
        "digest": record["digest"].lower(),
    }
    require(found == expected, "Markdown witness fields do not match collisions.json for " + pair_id)
    return pair_id


def run_self_tests():
    # 1. Cross-check bit-sliced S-box against NIST SP 800-232 Table 6 on all 32 inputs
    for x in range(32):
        st = [(x >> (4 - k)) & 1 for k in range(5)]
        bs = sbox_bitsliced(st)
        tb = sbox_table(st)
        require(
            [w & 1 for w in bs] == [w & 1 for w in tb],
            f"S-box ANF vs table mismatch at input {x:#04x}",
        )
    # 2. NIST SP 800-232 Table 12: official precomputed 12-round Ascon-Hash256 initial state
    kat = [
        0x9B1E5494E934D681,
        0x4BC3A01E333751D2,
        0xAE65396C6B34B81A,
        0x3C7FD4A4D56A4DB3,
        0x1A5C464906C5976D,
    ]
    require(permute([0x0000080100CC0002, 0, 0, 0, 0], 12, "nist_last") == kat, "NIST initialization KAT failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).with_name("collisions.json"),
        help="Path to structured collision witness JSON",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        help="Also verify Markdown witness fields against collisions.json",
    )
    parser.add_argument(
        "--negative-controls",
        action="store_true",
        help="Run negative controls (wrong constants, wrong round counts, bit-flipped message)",
    )
    args = parser.parse_args()

    run_self_tests()
    print("[PASS] NIST SP 800-232 S-box cross-check and 12-round initialization KAT")

    data = json.loads(args.data.read_text(encoding="utf-8"))
    require(data["schema"] == "ascon-hash256-sfs-collisions-v1", "Unexpected dataset schema")
    records = data["pairs"]
    require(bool(records) and len({r["id"] for r in records}) == len(records), "Missing or duplicate pair IDs")

    seen_digests = set()
    for record in records:
        digest, active_counts, round_weights = check_record(record, args.negative_controls)
        require(digest not in seen_digests, "Duplicate digest in dataset")
        seen_digests.add(digest)
        print(
            "[PASS] {}: {}, full 256-bit digest, 320-bit merge, active={}, weights={}".format(
                record["id"], record["rc_mode"], active_counts, round_weights
            )
        )

    if args.markdown:
        pair_id = check_markdown(args.markdown, records)
        print("[PASS] Displayed {}: Markdown IV, messages, and digest match verified dataset".format(pair_id))

    if args.negative_controls:
        print("[PASS] Negative controls (first-5 constants, 4r/6r rounds, 1-bit flip) all reject the pair")

    print("{} / {} collision pairs verified.".format(len(records), len(records)))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as err:
        print("[FAIL] " + str(err), file=sys.stderr)
        sys.exit(1)
