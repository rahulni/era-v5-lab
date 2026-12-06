#!/usr/bin/env python3
"""Team 9: read a dictionary's plain byte table, its duplicate_rows.tsv and its tokenizer.json (Lab 6, final dictionary).

TSAI's rule for the final dictionary (indic3, G3 6 Dec 15:33, #1510): the head and the embedding read the plain byte table,
one row per id, and never tokenizer.json:

  byte_table_lengths.u8   V bytes, the length of every row (1 to 32)
  byte_table_bytes.bin    the row bytes back to back, in id order
  byte_table_offsets.u32  V + 1 little-endian uint32: row i is bytes[offsets[i]:offsets[i + 1]]
  byte_table.sha256       "rows V", then "<sha256>  <name>" for the three files

A tokenizer.json holds one entry per distinct string, so an id whose bytes repeat an earlier id's has no entry: those ids are
listed in duplicate_rows.tsv (id, first_id_with_same_bytes). Team 5's week2 Artifacts needs an npz table and an entry for
every id, so it stops on these files; PlainTableArtifacts gives the same fields from them (bytes [V, pos_dim] uint8,
lengths [V] int16, pos_dim, tokenizer, tokenizer_sha, normalize_input, bos_id, pad_id, eos_id, encode(), identity()).

Checks, each naming the file and the first id that fails: the tokenizer.json sha256; the three files against
byte_table.sha256 and its row count against the expected vocabulary; offsets against lengths; every length 1 to pos_dim;
duplicate_rows.tsv equal to the repeats found in the table (no missing, extra or wrong line); every id either in
tokenizer.json or in duplicate_rows.tsv, never both, never neither; every tokenizer.json entry's bytes equal to its table
row (ByteLevel pieces decoded as in Team 5's raw_vocab.py, an added token's text read literally and taking precedence).

Ids come from the JSON, never from the Hugging Face tokenizer object: tokenizers (0.23.3) gives an added token whose id
is not in the vocab the next free number after the vocab instead of its JSON id. So TSAI's export writes every row, the
forced rows included, as a vocab piece at its own id (G3 6 Dec 19:22, #1510 head d41713dc, form A: "Ġ<PHONE>"), and the
HF ids equal the JSON's. A file in the old form (forced rows as added tokens) still loads; its renumbered added tokens
are listed in hf_id_mismatches and encode() refuses text; score production-encoded shards instead. No value of the
dictionary is fixed here: V, pos_dim and the tokenizer sha256 are given.

  python plain_byte_table.py --tokenizer tokenizer.json --table <dir> [--duplicate-rows <tsv>] \\
      --tokenizer-sha256 <sha> --vocab-size <V> --pos-dim <P>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

LENGTHS, BYTES, OFFSETS = "byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32"
TABLE_FILES = (LENGTHS, BYTES, OFFSETS)
SHA_FILE = "byte_table.sha256"
DUPLICATES_FILE = "duplicate_rows.tsv"
DUPLICATES_HEADER = "id\tfirst_id_with_same_bytes"
BOS, PAD, EOS = "<|begin_of_text|>", "<|pad|>", "<|endoftext|>"
HEX64 = re.compile(r"[0-9a-f]{64}")


class PlainTableError(ValueError):
    """The plain byte table, duplicate_rows.tsv or tokenizer.json is not what the rule says."""


def byte_level_decoder() -> dict:
    """str.translate table from GPT-2's byte-level characters to the bytes they stand for (as Team 5's raw_vocab.py and
    TSAI's export_tokenizer_json.py). Characters that are not in the alphabet map to U+FFFF, which latin-1 cannot encode,
    so a literal space or any other stray character in a piece fails."""
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = alphabet.copy()
    extra = 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    table = {c: "￿" for c in range(256)}
    table.update({c: chr(b) for b, c in zip(alphabet, chars)})
    return table


def _read(path: Path) -> bytes:
    if not path.is_file():
        raise PlainTableError(f"{path.name}: file not found in {path.parent.name}")
    return path.read_bytes()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_sha_file(text: str, name: str = SHA_FILE) -> tuple[int, dict]:
    """'rows V' then one '<sha256>  <name>' line for each of the three files, nothing else."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines or not re.fullmatch(r"rows \d+", lines[0].strip()):
        raise PlainTableError(f"{name}: first line must be 'rows <V>'")
    rows = int(lines[0].split()[1])
    hashes = {}
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) != 2 or not HEX64.fullmatch(parts[0]):
            raise PlainTableError(f"{name}: '{ln.strip()}' is not '<sha256>  <file>'")
        if parts[1] not in TABLE_FILES or parts[1] in hashes:
            raise PlainTableError(f"{name}: unexpected or repeated file '{parts[1]}'")
        hashes[parts[1]] = parts[0]
    missing = [n for n in TABLE_FILES if n not in hashes]
    if missing:
        raise PlainTableError(f"{name}: no sha256 for {', '.join(missing)}")
    return rows, hashes


def read_duplicates(text: str, n: int, name: str = DUPLICATES_FILE) -> tuple[np.ndarray, np.ndarray]:
    """(ids, first ids), sorted by id. Each id once; 0 <= first < id < n."""
    lines = text.splitlines()
    if not lines or lines[0].rstrip("\r") != DUPLICATES_HEADER:
        raise PlainTableError(f"{name}: header must be '{DUPLICATES_HEADER}' (tab-separated)")
    body = [ln for ln in lines[1:] if ln.strip()]
    pairs = np.empty((len(body), 2), dtype=np.int64)
    for k, ln in enumerate(body, 2):
        parts = ln.rstrip("\r").split("\t")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            raise PlainTableError(f"{name} line {k}: '{ln.strip()}' is not '<id>\\t<first id>'")
        pairs[k - 2] = int(parts[0]), int(parts[1])
    ids, firsts = pairs[:, 0], pairs[:, 1]
    bad = np.flatnonzero((ids >= n) | (firsts >= ids))
    if bad.size:
        i = int(bad[0])
        raise PlainTableError(f"{name}: id {ids[i]} -> {firsts[i]}: need first id < id < {n:,}")
    order = np.argsort(ids, kind="stable")
    ids, firsts = ids[order], firsts[order]
    repeated = np.flatnonzero(np.diff(ids) == 0)
    if repeated.size:
        raise PlainTableError(f"{name}: id {ids[int(repeated[0])]} is listed twice")
    return ids, firsts


def first_ids(rows: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """For every id, the first id with the same bytes (itself if its bytes are new)."""
    n, width = rows.shape
    key = np.empty((n, width + 1), dtype=np.uint8)
    key[:, 0] = lengths  # rows are zero-padded, so the length tells b"a" from b"a\x00"
    key[:, 1:] = rows
    _, first, inverse = np.unique(key.view(np.dtype((np.void, width + 1))).ravel(),
                                  return_index=True, return_inverse=True)
    return first[inverse.ravel()]


class PlainTableArtifacts:
    """Team 5's Artifacts fields, read from a plain byte table folder, duplicate_rows.tsv and tokenizer.json."""

    def __init__(self, tokenizer_path, table_dir, *, expected_tokenizer_sha: str, expected_vocab: int, pos_dim: int,
                 duplicates_path=None):
        from tokenizers import Tokenizer

        table_dir = Path(table_dir)
        tokenizer_path = Path(tokenizer_path)
        duplicates_path = Path(duplicates_path) if duplicates_path else table_dir / DUPLICATES_FILE
        if int(pos_dim) < 1 or int(expected_vocab) < 1:
            raise PlainTableError(f"pos_dim {pos_dim} and expected_vocab {expected_vocab} must be positive")
        self.pos_dim = pos_dim = int(pos_dim)

        # 1. The tokenizer identity, before any of its ids is used (one read: the hash and the parse see the same bytes).
        raw_tokenizer = _read(tokenizer_path)
        self.tokenizer_sha = _sha(raw_tokenizer)
        if self.tokenizer_sha != expected_tokenizer_sha:
            raise PlainTableError(f"{tokenizer_path.name}: sha256 {self.tokenizer_sha[:12]} is not the selected "
                                  f"tokenizer {str(expected_tokenizer_sha)[:12]}")

        # 2. The three files against byte_table.sha256, and its row count against the vocabulary.
        sha_text = _read(table_dir / SHA_FILE)
        n, recorded = read_sha_file(sha_text.decode("utf-8"))
        if n != expected_vocab:
            raise PlainTableError(f"{SHA_FILE}: rows {n:,}, but the expected vocabulary is {expected_vocab:,}")
        files = {name: _read(table_dir / name) for name in TABLE_FILES}
        for name, data in files.items():
            if _sha(data) != recorded[name]:
                raise PlainTableError(f"{name}: sha256 {_sha(data)[:12]} differs from {SHA_FILE} "
                                      f"({recorded[name][:12]})")
        self.table_file_sha = _sha(sha_text)  # hashes the three files and V
        self.file_sha256 = dict(recorded)

        # 3. Offsets against lengths; every length 1 to pos_dim.
        if len(files[OFFSETS]) % 4:
            raise PlainTableError(f"{OFFSETS}: {len(files[OFFSETS])} bytes is not a whole number of uint32")
        lengths = np.frombuffer(files[LENGTHS], dtype=np.uint8)
        offsets = np.frombuffer(files[OFFSETS], dtype="<u4").astype(np.int64)
        data = files[BYTES]
        if len(lengths) != n or len(offsets) != n + 1:
            raise PlainTableError(f"{LENGTHS} has {len(lengths):,} rows and {OFFSETS} {len(offsets):,} entries; "
                                  f"{SHA_FILE} says {n:,} rows (offsets: rows + 1)")
        if offsets[0] != 0 or offsets[-1] != len(data):
            raise PlainTableError(f"{OFFSETS}: must start at 0 and end at {BYTES}'s {len(data):,} bytes "
                                  f"(starts {offsets[0]}, ends {offsets[-1]:,})")
        bad = np.flatnonzero(np.diff(offsets) != lengths)
        if bad.size:
            i = int(bad[0])
            raise PlainTableError(f"{OFFSETS}: row {i} spans {offsets[i + 1] - offsets[i]} bytes, {LENGTHS} says "
                                  f"{lengths[i]}")
        bad = np.flatnonzero((lengths < 1) | (lengths > pos_dim))
        if bad.size:
            i = int(bad[0])
            raise PlainTableError(f"{LENGTHS}: id {i} has {lengths[i]} bytes; every row needs 1 to {pos_dim}")

        # 4. The head's layout, without a loop over rows: byte k of row i goes to rows[i, k].
        rows = np.zeros((n, pos_dim), dtype=np.uint8)
        total = len(data)
        flat = np.repeat(np.arange(n, dtype=np.int64) * pos_dim - offsets[:-1], lengths) + np.arange(total)
        rows.reshape(-1)[flat] = np.frombuffer(data, dtype=np.uint8)
        del flat
        self.bytes = rows
        self.lengths = lengths.astype(np.int16)
        h = hashlib.sha256(f"ke2-table-v2|raw|{pos_dim}|".encode())  # Team 5's content hash, comparable with an npz
        h.update(np.ascontiguousarray(self.bytes).tobytes())
        h.update(np.ascontiguousarray(self.lengths).tobytes())
        self.table_content_sha = h.hexdigest()

        # 5. duplicate_rows.tsv equal to the repeats in the table.
        raw_duplicates = _read(duplicates_path)
        self.duplicates_sha = _sha(raw_duplicates)
        self.duplicates_name = duplicates_path.name
        dup_ids, dup_firsts = read_duplicates(raw_duplicates.decode("utf-8"), n, duplicates_path.name)
        first = first_ids(self.bytes, self.lengths)
        repeat_ids = np.flatnonzero(first != np.arange(n))
        if not np.array_equal(dup_ids, repeat_ids) or not np.array_equal(dup_firsts, first[repeat_ids]):
            raise PlainTableError(self._duplicates_problem(dup_ids, dup_firsts, repeat_ids, first,
                                                           duplicates_path.name))
        self.duplicates = dict(zip(dup_ids.tolist(), dup_firsts.tolist()))

        # 6. tokenizer.json: every id in it or in the list (exactly one), every entry's bytes equal to its row.
        spec = json.loads(raw_tokenizer.decode("utf-8"))
        vocab = spec["model"]["vocab"]
        added = {}
        for t in spec.get("added_tokens", []):
            if t["id"] in added:
                raise PlainTableError(f"{tokenizer_path.name}: added token id {t['id']} appears twice")
            added[t["id"]] = t["content"]
        vocab_ids = np.fromiter(vocab.values(), dtype=np.int64, count=len(vocab))
        if np.unique(vocab_ids).size != vocab_ids.size:
            raise PlainTableError(f"{tokenizer_path.name}: two vocab pieces share an id")
        json_ids = np.union1d(vocab_ids, np.fromiter(added, dtype=np.int64, count=len(added)))
        if json_ids.size and (json_ids[0] < 0 or json_ids[-1] >= n):
            bad_id = int(json_ids[0] if json_ids[0] < 0 else json_ids[-1])
            raise PlainTableError(f"{tokenizer_path.name}: id {bad_id} is outside the table's {n:,} rows")
        count = np.bincount(json_ids, minlength=n) + np.bincount(dup_ids, minlength=n)
        if (count != 1).any():
            i = int(np.flatnonzero(count != 1)[0])
            where = (f"in both {tokenizer_path.name} and {duplicates_path.name}" if count[i] > 1 else
                     f"in neither {tokenizer_path.name} nor {duplicates_path.name}")
            raise PlainTableError(f"id {i} is {where}: every id must be in exactly one of them")
        self._check_rows(vocab, added, data, offsets.tolist(), tokenizer_path.name)
        self.json_ids = int(json_ids.size)

        # 7. The HF tokenizer, from the same bytes; its special ids must be the JSON's.
        self.tokenizer = Tokenizer.from_str(raw_tokenizer.decode("utf-8"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.normalize_input = spec.get("normalizer") is not None
        by_content = {c: i for i, c in added.items()}
        self.hf_id_mismatches = [(i, c, self.tokenizer.token_to_id(c)) for i, c in sorted(added.items())
                                 if self.tokenizer.token_to_id(c) != i]
        ids = {}
        for name in (BOS, PAD, EOS):
            ids[name] = by_content.get(name, vocab.get(name))
            if ids[name] is not None and self.tokenizer.token_to_id(name) != ids[name]:
                raise PlainTableError(f"{tokenizer_path.name}: {name} is id {ids[name]} in the JSON but "
                                      f"{self.tokenizer.token_to_id(name)} in the HF tokenizer")
        self.bos_id, self.pad_id, self.eos_id = ids[BOS], ids[PAD], ids[EOS]
        if self.bos_id is None or self.pad_id is None:
            raise PlainTableError(f"{tokenizer_path.name}: no {BOS} or {PAD} token")
        self.added_ids = sorted(added)

    @staticmethod
    def _duplicates_problem(dup_ids, dup_firsts, repeat_ids, first, name) -> str:
        listed = set(dup_ids.tolist())
        missing = sorted(set(repeat_ids.tolist()) - listed)
        extra = sorted(listed - set(repeat_ids.tolist()))
        wrong = [(i, f) for i, f in zip(dup_ids.tolist(), dup_firsts.tolist()) if i not in extra and first[i] != f]
        candidates = []
        if missing:
            candidates.append((missing[0], f"id {missing[0]} repeats id {int(first[missing[0]])}'s bytes but is not "
                                           f"listed"))
        if extra:
            candidates.append((extra[0], f"id {extra[0]} is listed, but its bytes are not an earlier row's"))
        if wrong:
            i, f = wrong[0]
            candidates.append((i, f"id {i} is listed with first id {f}, but the first id with its bytes is "
                                  f"{int(first[i])}"))
        return f"{name}: " + min(candidates)[1] + " (the list must equal the repeats in the byte table)"

    @staticmethod
    def _check_rows(vocab: dict, added: dict, data: bytes, off: list, name: str) -> None:
        """Every JSON entry against its table row. An added token's text is its bytes and wins over a piece with the same
        id (Team 5's raw_vocab precedence); a piece is ByteLevel characters."""
        for i, content in added.items():
            if content.encode("utf-8") != data[off[i]:off[i + 1]]:
                raise PlainTableError(f"{name}: id {i} (added token {content!r}) is {content.encode('utf-8')!r}, the "
                                      f"byte table has {data[off[i]:off[i + 1]]!r}")
        decode = byte_level_decoder()
        for piece, i in vocab.items():
            if i in added:
                continue
            try:
                raw = piece.translate(decode).encode("latin-1")
            except UnicodeEncodeError:
                raise PlainTableError(f"{name}: id {i} (piece {piece!r}) has a non-ByteLevel character") from None
            if raw != data[off[i]:off[i + 1]]:
                raise PlainTableError(f"{name}: id {i} (piece {piece!r}) is {raw!r}, the byte table has "
                                      f"{data[off[i]:off[i + 1]]!r}")

    def encode(self, text):
        """Team 5's Artifacts.encode: the tokenizer.json's ids, whose table bytes must rebuild the (normalized) text."""
        if not isinstance(text, str):
            raise ValueError("Expected a text string")
        if self.hf_id_mismatches:
            i, content, hf = self.hf_id_mismatches[0]
            raise PlainTableError(f"the HF tokenizer gives {len(self.hf_id_mismatches)} added tokens other ids than the "
                                  f"tokenizer.json (first: {content!r} is {i} in the JSON, {hf} in HF), so it cannot "
                                  "encode text for this table; score production-encoded shards instead")
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        raw = b"".join(self.bytes[i, : int(self.lengths[i])].tobytes() for i in ids)
        expected = self.tokenizer.normalizer.normalize_str(text) if self.normalize_input else text
        if raw != expected.encode("utf8"):
            raise ValueError("Tokenizer/table does not reconstruct the expected UTF-8 input")
        return ids

    def identity(self):
        """Team 5's identity() keys, plus the table format and the duplicate list."""
        return dict(tokenizer_sha256=self.tokenizer_sha, table_file_sha256=self.table_file_sha,
                    table_content_sha256=self.table_content_sha, vocab_size=len(self.lengths), pos_dim=self.pos_dim,
                    bos_id=self.bos_id, pad_id=self.pad_id, table_format="plain", duplicate_rows=self.duplicates_name,
                    duplicate_rows_sha256=self.duplicates_sha)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True, help="folder with the plain byte table")
    ap.add_argument("--duplicate-rows", type=Path, help=f"default: <table>/{DUPLICATES_FILE}")
    ap.add_argument("--tokenizer-sha256", required=True)
    ap.add_argument("--vocab-size", type=int, required=True)
    ap.add_argument("--pos-dim", type=int, required=True, help="the model's ke_max_pos")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        art = PlainTableArtifacts(a.tokenizer, a.table, expected_tokenizer_sha=a.tokenizer_sha256,
                                  expected_vocab=a.vocab_size, pos_dim=a.pos_dim, duplicates_path=a.duplicate_rows)
    except PlainTableError as e:
        print(f"FAIL: {e}")
        return 1
    print(f"PASS in {time.perf_counter() - t0:.1f} s: {len(art.lengths):,} rows, {art.json_ids:,} ids in tokenizer.json, "
          f"{len(art.duplicates):,} in {art.duplicates_name}; BOS {art.bos_id}, PAD {art.pad_id}, EOS {art.eos_id}")
    print(f"HF tokenizer ids that differ from the JSON's: {len(art.hf_id_mismatches)}"
          + (f" (first: {art.hf_id_mismatches[0][1]!r} {art.hf_id_mismatches[0][0]} -> {art.hf_id_mismatches[0][2]})"
             if art.hf_id_mismatches else ""))
    print(json.dumps(art.identity(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
