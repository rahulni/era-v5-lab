"""val_bpb.py with a plain byte table folder (the final dictionary's format, TSAI G3 6 Dec 15:33) read by
harness_lab/plain_byte_table.py.

1. No change for p1536: its npz table written as a plain table (no repeated rows) gives Team 5's fields and the same
   numbers as the npz, in shard and text mode.
2. The final dictionary's form, small: p1536, then learned units, the 12 forced rows and extra rows, written by the rule
   of TSAI's export scripts (#1510 head d41713dc, form A). Rows that repeat an earlier row are in duplicate_rows.tsv and
   not in tokenizer.json, four forced rows among them (<EMAIL>, <NAME>, " <EMAIL>", " <NAME>", as in indic3); every
   other row, the other 8 forced rows included, is a vocab piece at its own id ("Ġ<PHONE>"), no added token (TSAI, G3 6
   Dec 19:22). Shards from a stand-in for the production encoder (forced strings first, then a greedy longest match)
   score the repeated forced ids; text mode scores with the HF tokenizer, whose ids now equal the file's. Team 5's
   Artifacts stops on the same dictionary; bad input stops the run.

Nothing in val_bpb.py, Team 5's code or the loader is patched. CPU only, about a minute.

  python -m pytest -q teams/09-evaluation/val_bpb/tests/test_val_bpb_plain_table.py
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import val_bpb  # noqa: E402
from test_val_bpb import EOS, REPO, TEXTS, TINY, write_packs, write_shards  # noqa: E402

pytest.importorskip("torch")
TOKENIZER = REPO / "teams/03-tokenizer/release/tokenizer.json"
POS = TINY["ke_max_pos"]
PLACEHOLDERS = ("<EMAIL>", "<PHONE>", "<ADDRESS>", "<NAME>", "<ID>", "<SECRET>")
FORCED_ROWS = [p.encode() for p in PLACEHOLDERS] + [b" " + p.encode() for p in PLACEHOLDERS]
REPEATED_FORCED = (b"<EMAIL>", b"<NAME>", b" <EMAIL>", b" <NAME>")
# Learned units: words of the test texts (so the encoder uses them), the four forced strings as learned units (indic3:
# <EMAIL> is learned id 915243), and units that repeat an earlier row.
LEARNED = [b" monsoon", b" Kerala", b"<EMAIL>", b" farmers", b"<NAME>", b" <EMAIL>", b" <NAME>", b" return", b"the",
           " ನಗರ".encode(), b" monsoon", b"e"]
EXTRA = ["ಬೆಂಗಳೂರು".encode(), " ರಾಜಧಾನಿ".encode(), b" Kerala", "ಬೆಂಗಳೂರು".encode()]
TEXTS_PLAIN = {pack: list(texts) for pack, texts in TEXTS.items()}
TEXTS_PLAIN["en-dclm"].append("<EMAIL> wrote to <NAME> at <EMAIL>, id:<ID>. Reply to  <SECRET>; <email> stays.")
TEXTS_PLAIN["code-python"].append('send("<EMAIL>", to=<PHONE>, cc=(<NAME>), bcc= <NAME>)\n')
BATCH = ["--max-batch-tokens", "64"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def byte_level():
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = alphabet.copy(), 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(alphabet, chars)}


def p1536_rows():
    import numpy as np

    with np.load(REPO / val_bpb.BYTE_TABLE, allow_pickle=False) as z:
        b, n = z["bytes"], z["lengths"]
        return [b[i, : int(n[i])].tobytes() for i in range(len(n))]


def export(folder: Path, rows):
    """TSAI's export rule (#1510, form A): the plain table, and a tokenizer.json with p1536's entries plus one
    byte-level vocab piece at its own id per new distinct row above them, forced rows included; repeats in
    duplicate_rows.tsv."""
    import numpy as np

    folder.mkdir(parents=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.zeros(len(rows) + 1, dtype="<u4")
    offsets[1:] = np.cumsum(lengths.astype(np.uint64))
    files = {"byte_table_lengths.u8": lengths.tobytes(), "byte_table_bytes.bin": b"".join(rows),
             "byte_table_offsets.u32": offsets.tobytes()}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / "byte_table.sha256").write_text(
        f"rows {len(rows)}\n" + "".join(f"{sha256_bytes(d)}  {n}\n" for n, d in files.items()), encoding="utf-8",
        newline="\n")
    spec = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    base = len(spec["model"]["vocab"])
    to_char = byte_level()
    first, dups = {}, []
    for i, r in enumerate(rows):
        if r in first:
            dups.append((i, first[r]))
        else:
            first[r] = i
    tok = folder.parent / f"{folder.name}_tokenizer.json"
    (folder / "duplicate_rows.tsv").write_text(
        "id\tfirst_id_with_same_bytes\n" + "".join(f"{i}\t{j}\n" for i, j in dups), encoding="utf-8", newline="\n")
    if len(rows) == base:  # nothing above p1536: the release file itself, byte for byte (its sha256 is p1536's)
        tok.write_bytes(TOKENIZER.read_bytes())
        return tok, dict(dups)
    for i in range(base, len(rows)):
        if first[rows[i]] != i:
            continue
        spec["model"]["vocab"]["".join(to_char[b] for b in rows[i])] = i
    tok.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    return tok, dict(dups)


class ForcedFirst:
    """Stands in for the production encoder (TSAI's rule): the forced strings first, leftmost and longest (so " <EMAIL>"
    wins over "<EMAIL>" at a space), never merged; between them a greedy longest match over the first id of every other
    row. So the repeated forced ids are what it gives for placeholder text, as the production encoder does."""

    def __init__(self, rows, forced: dict, tokenizer_sha: str):
        self.tokenizer_sha, self.forced = tokenizer_sha, forced
        alternatives = sorted(forced, key=len, reverse=True)
        self.pattern = re.compile(b"|".join(map(re.escape, alternatives))) if alternatives else None
        reserved = set(forced.values())
        self.lookup = {}
        for i, r in enumerate(rows):
            if i not in reserved:
                self.lookup.setdefault(r, i)

    def greedy(self, raw):
        ids, i = [], 0
        while i < len(raw):
            n = next(n for n in range(min(POS, len(raw) - i), 0, -1) if raw[i:i + n] in self.lookup)
            ids.append(self.lookup[raw[i:i + n]])
            i += n
        return ids

    def encode(self, text):
        raw, ids, start = text.encode("utf-8"), [], 0
        for m in self.pattern.finditer(raw) if self.pattern else ():
            ids += self.greedy(raw[start:m.start()]) + [self.forced[m.group()]]
            start = m.end()
        return ids + self.greedy(raw[start:])


def counts_prior(root: Path, vocab: int, tok_sha: str) -> dict:
    """A unigram counts file of the vocabulary's size (Team 5's KAS reads p1536's 131,072-id file unless told)."""
    spec = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    specials = sorted(t["id"] for t in spec["added_tokens"])
    counts = {"tokenizer_sha256": tok_sha, "vocab_size": vocab, "total": [1] * vocab, "eos_id": EOS,
              "special_ids": specials,
              "summary": {"tokens": vocab, "ids_seen": vocab, "ids_zero": 0, "special_ids_seen": len(specials), "docs": 1},
              "sources": {"synthetic": {"sha256": "0" * 64, "bytes": 0, "docs": 1, "tokens": vocab}}}
    path = root / "counts.json"
    path.write_text(json.dumps(counts), encoding="utf-8", newline="\n")
    return {"path": str(path), "sha256": sha256_bytes(path.read_bytes()), "tokenizer_sha256": tok_sha}


def write_npz(path: Path, rows, tok_sha: str):
    """Team 4's format-v2 raw table of the same rows (what Team 5's Artifacts reads)."""
    import numpy as np

    b = np.zeros((len(rows), POS), dtype=np.uint8)
    n = np.array([len(r) for r in rows], dtype=np.int16)
    for i, r in enumerate(rows):
        b[i, : len(r)] = np.frombuffer(r, dtype=np.uint8)
    h = hashlib.sha256(f"ke2-table-v2|raw|{POS}|".encode())
    h.update(b.tobytes())
    h.update(n.tobytes())
    np.savez(path, bytes=b, lengths=n, pos_dim=np.int64(POS), kind=np.str_("raw"), format_version=np.int64(2),
             tokenizer_sha256=np.str_(tok_sha), table_sha256=np.str_(h.hexdigest()), n_truncated=np.int64(0),
             n_empty_rows=np.int64(0))


def run(out: Path, *args, config: Path, tokenizer: Path, tok_sha: str, table: Path):
    val_bpb.main([*args, "--repo", str(REPO), "--model-config", str(config), "--tokenizer", str(tokenizer),
                  "--tokenizer-sha256", tok_sha, "--byte-table", str(table), "--random-init", *BATCH,
                  "--out", str(out)])
    return json.loads((out / "val_bpb.json").read_text(encoding="utf-8"))


def write_config(path: Path, **model):
    path.write_text(json.dumps({"config": {"model": {**TINY, **model}}}), encoding="utf-8")
    return path


def numbers(doc):
    keep = ("pack", "bits", "bpb", "scored_tokens", "utf8_bytes", "ids_above_p1536")
    return [{k: row.get(k) for k in keep} for row in doc["result"]["packs"]], doc["result"]["all"]


# --- 1. p1536: plain folder == npz ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def p1536(tmp_path_factory):
    root = tmp_path_factory.mktemp("p1536")
    rows = p1536_rows()
    tok, dups = export(root / "table", rows)
    assert dups == {} and tok.read_bytes() == TOKENIZER.read_bytes()  # p1536 has no repeated row
    return dict(root=root, rows=rows, table=root / "table", tok=tok, sha=sha256_bytes(tok.read_bytes()),
                config=write_config(root / "config.json"))


def test_p1536_plain_table_gives_team5_fields(p1536):
    t5 = val_bpb.Team5(REPO)
    a = type("A", (), dict(tokenizer=TOKENIZER, byte_table=REPO / val_bpb.BYTE_TABLE,
                           tokenizer_sha256=val_bpb.P1536_SHA256))()
    team5 = val_bpb.load_artifacts(t5, a, {"vocab_size": 131072})
    a.byte_table, a.tokenizer, a.tokenizer_sha256 = p1536["table"], p1536["tok"], p1536["sha"]
    plain = val_bpb.load_artifacts(t5, a, {"vocab_size": 131072, "ke_max_pos": POS})
    import numpy as np

    assert np.array_equal(plain.bytes, team5.bytes) and np.array_equal(plain.lengths, team5.lengths)
    assert plain.lengths.dtype == team5.lengths.dtype and plain.bytes.dtype == team5.bytes.dtype
    assert plain.table_content_sha == team5.table_content_sha
    assert (plain.bos_id, plain.pad_id, plain.eos_id, plain.pos_dim, plain.normalize_input) == \
        (team5.bos_id, team5.pad_id, team5.eos_id, team5.pos_dim, team5.normalize_input)
    assert plain.hf_id_mismatches == []
    text = TEXTS["ind-kn-sangraha-v"][0] + TEXTS["code-python"][0]
    assert plain.encode(text) == team5.encode(text)


@pytest.mark.parametrize("mode", ["--shards", "--packs"])
def test_p1536_plain_table_scores_the_same_numbers_as_the_npz(tmp_path, p1536, mode):
    """The same p1536 tokenizer.json for both runs, so only the table format differs."""
    tok = p1536["tok"]
    write_npz(tmp_path / "table.npz", p1536["rows"], p1536["sha"])
    inputs = tmp_path / "in"
    if mode == "--shards":
        write_shards(inputs, ForcedFirst(p1536["rows"], {}, p1536["sha"]))
    else:
        write_packs(inputs)
    kw = dict(config=p1536["config"], tokenizer=tok, tok_sha=p1536["sha"])
    npz = run(tmp_path / "npz", mode, str(inputs), table=tmp_path / "table.npz", **kw)
    plain = run(tmp_path / "plain", mode, str(inputs), table=p1536["table"], **kw)
    assert numbers(npz) == numbers(plain)
    assert npz["header"]["byte_table_format"] == "npz" and plain["header"]["byte_table_format"] == "plain"
    assert npz["header"]["byte_table_sha256"] == sha256_bytes((tmp_path / "table.npz").read_bytes())
    assert plain["header"]["byte_table_sha256"] == sha256_bytes((p1536["table"] / "byte_table.sha256").read_bytes())


# --- 2. the final dictionary's form ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dic(tmp_path_factory):
    root = tmp_path_factory.mktemp("dictionary")
    rows = p1536_rows()
    forced_start = len(rows) + len(LEARNED)
    rows = rows + LEARNED + FORCED_ROWS + EXTRA
    tok, dups = export(root / "table", rows)
    sha = sha256_bytes(tok.read_bytes())
    forced = {r: forced_start + k for k, r in enumerate(FORCED_ROWS)}
    vocab = len(rows)
    config = write_config(root / "config.json", vocab_size=vocab, kas_prior=counts_prior(root, vocab, sha))
    encoder = ForcedFirst(rows, forced, sha)
    shards = root / "shards"
    write_shards(shards, encoder, texts_by_pack=TEXTS_PLAIN)
    return dict(root=root, rows=rows, table=root / "table", tok=tok, sha=sha, dups=dups, forced=forced, config=config,
                encoder=encoder, shards=shards)


def test_the_dictionary_has_indic3s_four_repeated_forced_rows(dic):
    repeated = {dic["forced"][r] for r in REPEATED_FORCED}
    assert repeated <= set(dic["dups"]) and len(dic["dups"]) > len(repeated)
    spec = json.loads(dic["tok"].read_text(encoding="utf-8"))
    assert not set(dic["forced"].values()) & {t["id"] for t in spec["added_tokens"]}  # form A: no forced added token
    vocab_ids = set(spec["model"]["vocab"].values())
    assert {i for r, i in dic["forced"].items() if r not in REPEATED_FORCED} <= vocab_ids and not repeated & vocab_ids
    assert spec["model"]["vocab"]["Ġ<PHONE>"] == dic["forced"][b" <PHONE>"]


def test_shards_score_the_repeated_forced_ids_over_the_stored_bytes(tmp_path, dic):
    doc = run(tmp_path / "out", "--shards", str(dic["shards"]), config=dic["config"], tokenizer=dic["tok"],
              tok_sha=dic["sha"], table=dic["table"])
    h, res = doc["header"], doc["result"]
    assert h["vocab_size"] == len(dic["rows"]) and h["byte_table_format"] == "plain"
    assert h["duplicate_rows"] == "duplicate_rows.tsv"
    assert h["duplicate_rows_sha256"] == sha256_bytes((dic["table"] / "duplicate_rows.tsv").read_bytes())
    ids = {pack: [dic["encoder"].encode(t) for t in texts] for pack, texts in TEXTS_PLAIN.items()}
    scored = {t for docs in ids.values() for d in docs for t in d}
    assert {dic["forced"][r] for r in REPEATED_FORCED} <= scored  # the repeated forced ids really are scored
    for row in res["packs"]:
        texts = TEXTS_PLAIN[row["pack"]]
        assert row["utf8_bytes"] == sum(len(t.encode("utf-8")) for t in texts)
        assert row["scored_tokens"] == sum(len(d) + 1 for d in ids[row["pack"]])
        assert row["ids_above_p1536"] == sum(t >= val_bpb.P1536_VOCAB for d in ids[row["pack"]] for t in d) > 0
        assert math.isfinite(row["bpb"]) and row["bpb"] > 0


def test_team5_artifacts_stops_on_the_same_dictionary(tmp_path, dic):
    write_npz(tmp_path / "table.npz", dic["rows"], dic["sha"])
    with pytest.raises(ValueError, match="hole in id space|Vocabulary mismatch"):
        run(tmp_path / "out", "--shards", str(dic["shards"]), config=dic["config"], tokenizer=dic["tok"],
            tok_sha=dic["sha"], table=tmp_path / "table.npz")


def test_text_mode_scores_with_hf_ids_that_equal_the_json(tmp_path, dic):
    """Form A: the HF tokenizer's ids are the file's, so text mode runs. p1536's ignore_merges gives a word that is a
    whole learned piece that piece's id (" monsoon"); a placeholder is split by the pre-tokenizer, so HF never gives a
    forced id (only the production encoder does: score its shards). A pack where HF reaches no dictionary id still stops
    (val_bpb's own guard). The old added-token form is in test_plain_byte_table.py."""
    kw = dict(config=dic["config"], tokenizer=dic["tok"], tok_sha=dic["sha"], table=dic["table"])
    reach = {pack: TEXTS_PLAIN[pack] for pack in ("en-dclm", "ind-kn-sangraha-v")}
    write_packs(tmp_path / "packs", reach)
    doc = run(tmp_path / "out", "--packs", str(tmp_path / "packs"), **kw)
    assert doc["header"]["byte_table_format"] == "plain"
    rows = doc["result"]["packs"]
    assert {row["pack"] for row in rows} == set(reach)
    assert all(math.isfinite(row["bpb"]) and row["bpb"] > 0 and row["ids_above_p1536"] > 0 for row in rows)
    write_packs(tmp_path / "code", {"code-python": TEXTS_PLAIN["code-python"]})
    with pytest.raises(SystemExit, match="code-python.jsonl: .* gave none above p1536's"):
        run(tmp_path / "out2", "--packs", str(tmp_path / "code"), **kw)
    art = val_bpb.plain_table_module().PlainTableArtifacts(
        dic["tok"], dic["table"], expected_tokenizer_sha=dic["sha"], expected_vocab=len(dic["rows"]), pos_dim=POS)
    assert art.hf_id_mismatches == []
    ids = {t for texts in TEXTS_PLAIN.values() for text in texts for t in art.encode(text)}
    assert dic["rows"].index(b" monsoon") in ids and not ids & set(dic["forced"].values())


def test_a_bad_duplicate_list_stops_the_run(tmp_path, dic):
    import shutil

    table = tmp_path / "table"
    shutil.copytree(dic["table"], table)
    lines = (table / "duplicate_rows.tsv").read_text(encoding="utf-8").splitlines()
    gone = int(lines[1].split("\t")[0])
    (table / "duplicate_rows.tsv").write_text("\n".join([lines[0]] + lines[2:]) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(SystemExit, match=rf"plain byte table: duplicate_rows.tsv: id {gone} repeats id \d+'s bytes but "
                                         r"is not listed"):
        run(tmp_path / "out", "--shards", str(dic["shards"]), config=dic["config"], tokenizer=dic["tok"],
            tok_sha=dic["sha"], table=table)


def test_the_duplicate_list_can_be_given_from_another_folder(tmp_path, dic):
    import shutil

    table, docs = tmp_path / "table", tmp_path / "docs"
    shutil.copytree(dic["table"], table)
    docs.mkdir()
    (table / "duplicate_rows.tsv").rename(docs / "duplicate_rows.tsv")
    doc = run(tmp_path / "out", "--shards", str(dic["shards"]), "--duplicate-rows", str(docs / "duplicate_rows.tsv"),
              config=dic["config"], tokenizer=dic["tok"], tok_sha=dic["sha"], table=table)
    assert doc["header"]["duplicate_rows"] == "duplicate_rows.tsv"


def test_a_plain_table_needs_ke_max_pos_and_duplicate_rows_needs_a_folder(tmp_path, dic):
    model = json.loads(dic["config"].read_text(encoding="utf-8"))["config"]["model"]
    model.pop("ke_max_pos")
    no_pos = tmp_path / "no_pos.json"
    no_pos.write_text(json.dumps({"config": {"model": model}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="needs the model config's ke_max_pos"):
        run(tmp_path / "a", "--shards", str(dic["shards"]), config=no_pos, tokenizer=dic["tok"], tok_sha=dic["sha"],
            table=dic["table"])
    with pytest.raises(SystemExit):  # argparse error, exit code 2
        run(tmp_path / "b", "--shards", str(dic["shards"]), "--duplicate-rows", str(dic["table"] / "duplicate_rows.tsv"),
            config=dic["config"], tokenizer=TOKENIZER, tok_sha=val_bpb.P1536_SHA256, table=REPO / val_bpb.BYTE_TABLE)
