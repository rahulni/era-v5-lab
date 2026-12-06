"""Tests for plain_byte_table.py (Lab 6: the final dictionary's plain byte table and duplicate_rows.tsv).

    pytest teams/09-evaluation/harness_lab/tests/test_plain_byte_table.py -q

A small dictionary stands in for indic3, written by the same rule as TSAI's export scripts (#1510 head d41713dc,
package/export_byte_table.py and export_tokenizer_json.py, form A): a byte-level base with BOS, PAD and EOS, learned
units, the 12 forced rows, then extra rows. Some rows repeat an earlier row's bytes, among them four forced rows, as in
indic3: <EMAIL> and <NAME> repeat learned units, and so do " <EMAIL>" and " <NAME>". A repeated row has no
tokenizer.json entry and is listed in duplicate_rows.tsv. Every other row above the base, the other 8 forced rows
included, is a vocab piece at its own id in the byte-level alphabet ("Ġ<PHONE>"), no added token (TSAI, G3 6 Dec
19:22). One test keeps the old form (forced rows as added tokens), which the HF tokenizer numbers differently. CPU only,
no repo file needed (the Team 5 comparison is skipped without a lab checkout).
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tokenizers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plain_byte_table as pbt  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
RAW_VOCAB = REPO / "teams/05-architecture/harness/week2/raw_vocab.py"
POS = 32
PLACEHOLDERS = ("<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>")
FORCED_ROWS = [p.encode() for p in PLACEHOLDERS] + [b" " + p.encode() for p in PLACEHOLDERS]
REPEATED_FORCED = (b"<EMAIL>", b"<NAME>", b" <EMAIL>", b" <NAME>")  # indic3's four (TSAI, G3 6 Dec 15:33)
LEARNED = [b"hello", b" world", b"the", b" the", b"<EMAIL>", b"a", b"the", b"<NAME>", b" <EMAIL>", b"xyzq", b" <NAME>",
           b"\xe0\xa4\xa8"]  # "a" repeats a base byte; the second "the" repeats the first
EXTRA = ["नम".encode(), "स्ते".encode(), b"hello", "नम".encode(), b" \xe0\xa4\xa8"]
SPECIALS = (pbt.BOS, pbt.PAD, pbt.EOS)


def byte_level_encoder():
    """byte -> GPT-2 byte-level character (the inverse of the loader's decoder)."""
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = alphabet.copy(), 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(alphabet, chars)}


ENC = byte_level_encoder()


def piece(raw: bytes) -> str:
    return "".join(ENC[b] for b in raw)


def base():
    """A byte-level base like p1536's: one piece per byte, then BOS, PAD, EOS as pieces and as special added tokens.
    ignore_merges as in p1536: HF gives a word that is a whole vocab piece that piece's id."""
    rows = [bytes([b]) for b in range(256)] + [s.encode() for s in SPECIALS]
    vocab = {piece(bytes([b])): b for b in range(256)}
    added = []
    for k, s in enumerate(SPECIALS, 256):
        vocab[s] = k
        added.append({"id": k, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                      "normalized": False, "special": True})
    spec = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "post_processor": None,
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                      "vocab": vocab, "merges": []}}
    return rows, spec


def write_table(d: Path, rows, sha_rows=None):
    """TSAI's export_byte_table.py layout. sha_rows: the row count written in byte_table.sha256 (default: the real one)."""
    d.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.zeros(len(rows) + 1, dtype="<u4")
    offsets[1:] = np.cumsum(lengths.astype(np.uint64))
    (d / pbt.LENGTHS).write_bytes(lengths.tobytes())
    (d / pbt.OFFSETS).write_bytes(offsets.tobytes())
    (d / pbt.BYTES).write_bytes(b"".join(rows))
    reseal(d, len(rows) if sha_rows is None else sha_rows)


def reseal(d: Path, n: int | None = None):
    """Rewrite byte_table.sha256 for the files as they are now (to test checks after the hash check)."""
    if n is None:
        n = int((d / pbt.SHA_FILE).read_text().split()[1])
    lines = [f"rows {n}"] + [f"{hashlib.sha256((d / f).read_bytes()).hexdigest()}  {f}" for f in pbt.TABLE_FILES]
    (d / pbt.SHA_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build(root: Path, learned=LEARNED, extra=EXTRA, forced_form="piece", normalizer=None):
    """The dictionary in indic3's layout (base, learned, 12 forced, extra), exported by TSAI's rule. forced_form:
    "piece" (a vocab piece "Ġ<PHONE>" at its own id, the rule: form A), "plain-added" (added token " <PHONE>", the old
    form), "bytelevel-added" (added token "Ġ<PHONE>") or "space-piece" (a vocab piece with a literal space)."""
    rows, spec = base()
    n_base = len(rows)
    forced_start = n_base + len(learned)
    rows = rows + list(learned) + FORCED_ROWS + list(extra)
    if normalizer:
        spec["normalizer"] = normalizer
    first, dups = {}, []
    for i, r in enumerate(rows):
        if r in first:
            dups.append((i, first[r]))
        else:
            first[r] = i
    for i in range(n_base, len(rows)):
        if first[rows[i]] != i:
            continue
        if forced_form != "piece" and forced_start <= i < forced_start + len(FORCED_ROWS):
            content = rows[i].decode()
            if forced_form == "space-piece" and content.startswith(" "):
                spec["model"]["vocab"][content] = i
                continue
            if forced_form == "bytelevel-added":
                content = content.replace(" ", "Ġ")
            spec["added_tokens"].append({"id": i, "content": content, "single_word": False, "lstrip": False,
                                         "rstrip": False, "normalized": False, "special": False})
        else:
            spec["model"]["vocab"][piece(rows[i])] = i
    table = root / "table"
    write_table(table, rows)
    tok = root / "tokenizer.json"
    tok.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    (table / pbt.DUPLICATES_FILE).write_text(
        "id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in dups), encoding="utf-8", newline="\n")
    forced = {r: forced_start + k for k, r in enumerate(FORCED_ROWS)}
    return dict(root=root, table=table, tokenizer=tok, rows=rows, dups=dict(dups), forced=forced, spec=spec,
                sha=hashlib.sha256(tok.read_bytes()).hexdigest())


def load(b, **kw):
    args = dict(expected_tokenizer_sha=b["sha"], expected_vocab=len(b["rows"]), pos_dim=POS)
    args.update(kw)
    return pbt.PlainTableArtifacts(b["tokenizer"], b["table"], **args)


@pytest.fixture
def dic(tmp_path):
    return build(tmp_path)


# --- the rule, read correctly -------------------------------------------------------------------------------------------

def test_every_row_including_the_repeated_ones_has_its_bytes(dic):
    art = load(dic)
    rows = dic["rows"]
    assert art.bytes.shape == (len(rows), POS) and art.bytes.dtype == np.uint8
    assert art.lengths.dtype == np.int16 and art.lengths.tolist() == [len(r) for r in rows]
    for i, r in enumerate(rows):
        assert art.bytes[i, : art.lengths[i]].tobytes() == r
        assert not art.bytes[i, art.lengths[i]:].any()
    assert art.duplicates == dic["dups"]
    assert art.json_ids + len(art.duplicates) == len(rows)


def test_four_forced_rows_are_repeats_and_the_other_eight_vocab_pieces_at_their_own_ids(dic):
    art = load(dic)
    forced = dic["forced"]
    repeated = {forced[r] for r in REPEATED_FORCED}
    assert repeated <= set(art.duplicates) and len(repeated) == 4
    for r in REPEATED_FORCED:
        i = forced[r]
        assert dic["rows"][art.duplicates[i]] == r  # the first id with the same bytes: a learned unit
        assert art.bytes[i, : art.lengths[i]].tobytes() == r
    assert not set(forced.values()) & {t["id"] for t in dic["spec"]["added_tokens"]}  # no forced row is an added token
    vocab = dic["spec"]["model"]["vocab"]
    others = {r: i for r, i in forced.items() if r not in REPEATED_FORCED}
    assert len(others) == 8
    for r, i in others.items():
        assert vocab[piece(r)] == i and art.tokenizer.token_to_id(piece(r)) == i  # HF agrees with the JSON
        assert art.bytes[i, : art.lengths[i]].tobytes() == r
    assert vocab["Ġ<PHONE>"] == forced[b" <PHONE>"] and art.lengths[forced[b" <PHONE>"]] == 8
    assert art.hf_id_mismatches == []


def test_fields_match_team5_artifacts(dic):
    art = load(dic)
    assert (art.bos_id, art.pad_id, art.eos_id) == (256, 257, 258)
    assert art.pos_dim == POS and art.normalize_input is False
    ident = art.identity()
    team5_keys = {"tokenizer_sha256", "table_file_sha256", "table_content_sha256", "vocab_size", "pos_dim", "bos_id",
                  "pad_id"}
    assert team5_keys <= set(ident) and ident["table_format"] == "plain" and ident["vocab_size"] == len(dic["rows"])
    json.dumps(ident)  # Team 5's window cache key needs it as JSON
    h = hashlib.sha256(f"ke2-table-v2|raw|{POS}|".encode())  # Team 5's content hash over the same arrays
    h.update(art.bytes.tobytes())
    h.update(art.lengths.tobytes())
    assert ident["table_content_sha256"] == h.hexdigest()
    assert ident["table_file_sha256"] == hashlib.sha256((dic["table"] / pbt.SHA_FILE).read_bytes()).hexdigest()


def test_no_layout_value_is_fixed_in_the_loader(tmp_path):
    """Another size and other positions for the forced rows load the same way (TSAI 6 Dec 15:51: no fixed stage values)."""
    b = build(tmp_path, learned=[b"q", b"<NAME>", b"zz"] * 3, extra=[b"k" * 32, b"zz"])
    art = load(b)
    assert len(art.lengths) == len(b["rows"]) and art.lengths.max() == 32
    assert art.duplicates == b["dups"] and b["forced"][b"<NAME>"] in art.duplicates


def test_duplicate_list_elsewhere_is_given_by_path(dic, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (dic["table"] / pbt.DUPLICATES_FILE).rename(docs / pbt.DUPLICATES_FILE)
    with pytest.raises(pbt.PlainTableError, match="duplicate_rows.tsv: file not found"):
        load(dic)
    assert load(dic, duplicates_path=docs / pbt.DUPLICATES_FILE).duplicates == dic["dups"]


def test_old_added_token_form_is_renumbered_by_hf_so_encode_refuses(tmp_path):
    """The old form (forced rows as added tokens with a plain space, before TSAI's 19:22 change). tokenizers (0.23.3)
    gives the k-th added token that is not in the vocab the number len(vocab) + k, not its JSON id. Here two of the 8
    land on their own id by chance; in indic3 none did (len(vocab) 1,202,471, forced ids 1,131,07x). The table rows
    still load; only text encoding refuses."""
    dic = build(tmp_path, forced_form="plain-added")
    art = load(dic)
    vocab = dic["spec"]["model"]["vocab"]
    added_only = [i for r, i in sorted(dic["forced"].items(), key=lambda x: x[1]) if r not in REPEATED_FORCED]
    hf = {i: len(vocab) + k for k, i in enumerate(added_only)}
    assert [art.tokenizer.token_to_id(dic["rows"][i].decode()) for i in added_only] == [hf[i] for i in added_only]
    assert art.hf_id_mismatches == [(i, dic["rows"][i].decode(), hf[i]) for i in added_only if hf[i] != i]
    assert len(art.hf_id_mismatches) == 6
    with pytest.raises(pbt.PlainTableError, match="other ids than the tokenizer.json"):
        art.encode("hello <PHONE>")


def test_encode_rebuilds_the_text_when_hf_agrees(dic):
    """Form A: HF ids are the JSON's, so encode works as Team 5's. A whole word that is a learned piece comes out as
    that id (ignore_merges); a placeholder is split by the pre-tokenizer, so HF never gives a forced id."""
    art = load(dic)
    assert art.hf_id_mismatches == []
    text = "hello world <PHONE>, नमस्ते"
    ids = art.encode(text)
    assert b"".join(art.bytes[i, : art.lengths[i]].tobytes() for i in ids) == text.encode()
    assert dic["rows"].index(b"hello") in ids
    assert not set(ids) & set(dic["forced"].values())


def test_rows_equal_team5_raw_token_bytes_on_the_renumbered_spec(dic):
    """TSAI's check_exports.py method: the ids with an entry, renumbered 0..n-1, through Team 5's own reader."""
    if not RAW_VOCAB.is_file():
        pytest.skip("no lab checkout with Team 5's raw_vocab.py")
    spec_ = importlib.util.spec_from_file_location("team5_raw_vocab", RAW_VOCAB)
    rv = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(rv)
    art = load(dic)
    s = dic["spec"]
    id2piece = {i: p for p, i in s["model"]["vocab"].items()}
    added = {t["id"]: t["content"] for t in s["added_tokens"]}
    kept = [i for i in range(len(dic["rows"])) if i not in art.duplicates]
    vocab2, added2 = {}, []
    for k, i in enumerate(kept):
        if i in added:
            added2.append({"id": k, "content": added[i]})
        else:
            vocab2[id2piece[i]] = k
    got = rv.raw_token_bytes({"model": {"vocab": vocab2}, "added_tokens": added2}, len(kept), max_bytes=POS)
    assert [art.bytes[i, : art.lengths[i]].tobytes() for i in kept] == list(got)


# --- bad input stops, naming the file and the id ---------------------------------------------------------------------

def edit_duplicates(b, fn):
    p = b["table"] / pbt.DUPLICATES_FILE
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(fn(lines)) + "\n", encoding="utf-8", newline="\n")


def edit_tokenizer(b, fn):
    spec = json.loads(b["tokenizer"].read_text(encoding="utf-8"))
    fn(spec)
    b["tokenizer"].write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    b["sha"] = hashlib.sha256(b["tokenizer"].read_bytes()).hexdigest()


def edit_table(b, name, fn, sealed=True):
    p = b["table"] / name
    p.write_bytes(fn(bytearray(p.read_bytes())))
    if sealed:
        reseal(b["table"])


def first_dup(b, rows=None):
    return min(b["dups"]) if rows is None else min(i for i in b["dups"] if b["rows"][i] in rows)


def unique_learned(b, raw):
    return b["rows"].index(raw)


CASES = {
    "duplicate list misses a line": (
        lambda b: edit_duplicates(b, lambda ls: [ls[0]] + ls[2:]),
        lambda b: rf"duplicate_rows.tsv: id {first_dup(b)} repeats id {b['dups'][first_dup(b)]}'s bytes but is not listed"),
    "duplicate list has an extra line": (
        lambda b: edit_duplicates(b, lambda ls: ls + [f"{unique_learned(b, b'xyzq')}\t1"]),
        lambda b: rf"id {unique_learned(b, b'xyzq')} is listed, but its bytes are not an earlier row's"),
    "duplicate list has a wrong first id": (
        lambda b: edit_duplicates(b, lambda ls: [re.sub(r"\t\d+$", "\t1", ln) if ln.startswith(f"{first_dup(b)}\t")
                                                 else ln for ln in ls]),
        lambda b: rf"id {first_dup(b)} is listed with first id 1, but the first id with its bytes is "
                  rf"{b['dups'][first_dup(b)]}"),
    "a forced repeat listed twice": (
        lambda b: edit_duplicates(b, lambda ls: ls + [f"{b['forced'][b'<EMAIL>']}\t{b['dups'][b['forced'][b'<EMAIL>']]}"]),
        lambda b: rf"id {b['forced'][b'<EMAIL>']} is listed twice"),
    "duplicate list header": (
        lambda b: edit_duplicates(b, lambda ls: ["id,first"] + ls[1:]),
        lambda b: r"duplicate_rows.tsv: header must be"),
    "duplicate list line is not two ids": (
        lambda b: edit_duplicates(b, lambda ls: ls + ["300 12"]),
        lambda b: r"duplicate_rows.tsv line \d+: '300 12' is not"),
    "a repeated forced row also in tokenizer.json": (
        lambda b: edit_tokenizer(b, lambda s: s["added_tokens"].append(
            {"id": b["forced"][b"<EMAIL>"], "content": "<EMAIL>", "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": False})),
        lambda b: rf"id {b['forced'][b'<EMAIL>']} is in both tokenizer.json and duplicate_rows.tsv"),
    "an id in neither file": (
        lambda b: edit_tokenizer(b, lambda s: s["model"]["vocab"].pop(piece(b"xyzq"))),
        lambda b: rf"id {unique_learned(b, b'xyzq')} is in neither tokenizer.json nor duplicate_rows.tsv"),
    "an id beyond the table in tokenizer.json": (
        lambda b: edit_tokenizer(b, lambda s: s["model"]["vocab"].__setitem__("zzzz", len(b["rows"]))),
        lambda b: rf"tokenizer.json: id {len(b['rows'])} is outside the table"),
    "one table byte changed": (
        lambda b: edit_table(b, pbt.BYTES, lambda d: d[:-1] + b"!", sealed=False),
        lambda b: r"byte_table_bytes.bin: sha256 \w+ differs from byte_table.sha256"),
    "one table byte changed, hashes rewritten": (
        lambda b: edit_table(b, pbt.BYTES, lambda d: d.replace(b"xyzq", b"xyzr")),
        lambda b: rf"tokenizer.json: id {unique_learned(b, b'xyzq')} \(piece 'xyzq'\) is b'xyzq', the byte table has "
                  r"b'xyzr'"),
    "rows in the sha file differ from the vocabulary": (
        lambda b: reseal(b["table"], len(b["rows"]) + 1),
        lambda b: rf"byte_table.sha256: rows {len(b['rows']) + 1:,}, but the expected vocabulary is {len(b['rows']):,}"),
    "sha file names another file": (
        lambda b: (b["table"] / pbt.SHA_FILE).write_text(
            (b["table"] / pbt.SHA_FILE).read_text().replace(pbt.BYTES, "bytes.bin")),
        lambda b: r"byte_table.sha256: unexpected or repeated file 'bytes.bin'"),
    "offsets do not match lengths": (
        lambda b: edit_table(b, pbt.LENGTHS, lambda d: d[:270] + bytes([d[270] + 1]) + d[271:]),
        lambda b: r"byte_table_offsets.u32: row 270 spans \d+ bytes, byte_table_lengths.u8 says \d+"),
    "a row of 0 bytes": (
        lambda b: write_table(b["table"], b["rows"][:5] + [b""] + b["rows"][6:]),
        lambda b: r"byte_table_lengths.u8: id 5 has 0 bytes; every row needs 1 to 32"),
    "bytes file cut short": (
        lambda b: edit_table(b, pbt.BYTES, lambda d: d[:-3]),
        lambda b: r"byte_table_offsets.u32: must start at 0 and end at byte_table_bytes.bin's"),
    "a table file is missing": (
        lambda b: (b["table"] / pbt.OFFSETS).unlink(),
        lambda b: r"byte_table_offsets.u32: file not found"),
    "another tokenizer.json": (
        lambda b: b.__setitem__("sha", "0" * 64),
        lambda b: r"tokenizer.json: sha256 \w+ is not the selected tokenizer 000000000000"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_bad_input_stops_and_names_the_id(dic, case):
    break_it, message = CASES[case]
    break_it(dic)
    with pytest.raises(pbt.PlainTableError, match=message(dic)):
        load(dic)


def test_a_row_longer_than_pos_dim_stops(dic):
    with pytest.raises(pbt.PlainTableError, match=r"byte_table_lengths.u8: id 256 has 17 bytes; every row needs 1 to 4"):
        load(dic, pos_dim=4)


@pytest.mark.parametrize("form, message", [
    ("bytelevel-added", r"added token 'Ġ<PHONE>'\) is b'\\xc4\\xa0<PHONE>', the byte table has b' <PHONE>'"),
    ("space-piece", r"\(piece ' <PHONE>'\) has a non-ByteLevel character"),
], ids=["added token Ġ<PHONE>", "vocab piece with a literal space"])
def test_a_leading_space_forced_row_in_the_wrong_form_stops(tmp_path, form, message):
    """TSAI's rule (form A): a leading-space forced row is the vocab piece "Ġ<PHONE>". "Ġ<PHONE>" as an added token is
    read literally (10 bytes), and a vocab piece with a literal space is not ByteLevel: both stop with the row's id."""
    b = build(tmp_path, forced_form=form)
    with pytest.raises(pbt.PlainTableError, match=message):
        load(b)


def test_command_line_reports_pass_and_fail(dic, capsys):
    args = ["--tokenizer", str(dic["tokenizer"]), "--table", str(dic["table"]), "--tokenizer-sha256", dic["sha"],
            "--vocab-size", str(len(dic["rows"])), "--pos-dim", str(POS)]
    assert pbt.main(args) == 0
    out = capsys.readouterr().out
    assert out.startswith("PASS") and f"{len(dic['dups'])} in duplicate_rows.tsv" in out
    assert "HF tokenizer ids that differ from the JSON's: 0\n" in out
    assert pbt.main(args[:-4] + ["--vocab-size", "7", "--pos-dim", str(POS)]) == 1
    assert capsys.readouterr().out.startswith("FAIL: byte_table.sha256: rows")
