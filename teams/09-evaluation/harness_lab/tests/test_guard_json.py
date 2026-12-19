"""The guard result of a lab score is stored, not only printed (eval review E9), with the encode and truncation counts
(E13): Team5Scorer writes <result>.guard.json next to the result file. No checkpoint, tokenizer, byte table or lm-eval
run is needed: lm-eval and the model are replaced by stand-ins that move LabLM's counters.

    pytest teams/09-evaluation/harness_lab/tests/test_guard_json.py -q
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lm_eval_lab  # noqa: E402
from lm_eval_lab import Team5Scorer  # noqa: E402

GUARD = yaml.safe_load((HERE.parent / "eval_lab_v1.yaml").read_text(encoding="utf-8"))["guard"]
MILU = ["milu_Hindi", "milu_Telugu", "milu_Tamil", "milu_Bengali"]
COUNTERS = ("encode_fallbacks", "truncated_requests", "requests_scored", "rows_scored", "boundary_merges")


def rec(task, value, n, primary=True):
    return {"task": task, "metric": "acc", "primary": primary, "value": value, "n_items": n}


def tier_a(mmlu=30.0, milu=20.0, skip=()):
    return [rec("mmlu", mmlu, 570), rec("mmlu", 99.0, 570, primary=False)] + [
        rec(t, milu, 100) for t in MILU if t not in skip]


def scorer(limit=None):
    s = object.__new__(Team5Scorer)
    s.a = SimpleNamespace(limit=limit, tier="A", max_batch_tokens=16384)
    s.guard = dict(GUARD)
    return s


# ---- the guard numbers -------------------------------------------------------------------------------------------

def test_a_complete_tier_a_run_returns_the_numbers_it_prints(capsys):
    got = scorer().print_guard(tier_a())
    # (30 x 570 + 20 x 400) / 970; the line is the one the step-0 and step-1,221 evidence quotes, unchanged
    assert capsys.readouterr().out == ("GUARD pooled freeze-set accuracy 25.88 on 970 items, complete True, "
                                       "below the 22.2 floor False\n")
    assert got == {"pooled": 25.88, "items": 970, "complete": True, "floor": 22.2, "below_floor": False,
                   "chance": 25.0, "items_per_task": {"mmlu": 570, **{t: 100 for t in MILU}},
                   "expected_items": GUARD["expected_items"]}


def test_a_score_under_the_floor_says_so(capsys):
    got = scorer().print_guard(tier_a(mmlu=20.0, milu=20.0))
    assert got["pooled"] == 20.0 and got["below_floor"] is True
    assert capsys.readouterr().out.endswith("below the 22.2 floor True\n")


@pytest.mark.parametrize("limit,skip", [(10, ()), (None, ("milu_Bengali",))])
def test_a_test_run_or_a_missing_task_is_not_complete(limit, skip):
    got = scorer(limit).print_guard(tier_a(skip=skip))
    assert got["complete"] is False and got["items"] == 970 - 100 * len(skip)


def test_tier_b_has_no_guard(capsys):
    assert scorer().print_guard([rec("arc_challenge", 40.0, 500)]) is None
    assert capsys.readouterr().out == ""


# ---- score(): counts per group and in total ----------------------------------------------------------------------

class StandInLM:
    """LabLM's counters, without a model."""

    def __init__(self, *args, **kwargs):
        for name in COUNTERS:
            setattr(self, name, 0)


# what each task adds to the counters while lm-eval scores it (Bengali has the normalizer fallbacks)
ADDS = {"mmlu": (0, 0, 2280, 570, 0), "milu_Hindi": (0, 3, 400, 100, 0), "milu_Telugu": (0, 4, 400, 100, 0),
        "milu_Tamil": (0, 5, 400, 100, 0), "milu_Bengali": (2, 6, 400, 100, 0), "arc_challenge": (0, 0, 2000, 500, 0)}


def stand_in_evaluate_group(lm, group, spec, tm, limit=None):
    for e in group["tasks"]:
        for name, n in zip(COUNTERS, ADDS[e["task"]]):
            setattr(lm, name, getattr(lm, name) + n)
        n = {"mmlu": 570, "arc_challenge": 500}.get(e["task"], 100)
        yield e, {"results": {e["task"]: {"acc,none": 0.3}}, "n": {e["task"]: {"effective": n, "original": n}}}


def groups_for(tier):
    """The config groups of `tier`, cut down: mmlu and the 4 MILU tasks (freeze), arc_challenge (diagnostic)."""
    seed = {"random": 0, "numpy": 0, "torch": 0, "fewshot": 0}
    mmlu = {"task": "mmlu", "num_fewshot": 0, "limit": 10, "role": "freeze", "primary": "acc"}
    arc = {"task": "arc_challenge", "num_fewshot": 0, "limit": 500, "role": "diagnostic", "primary": "acc_norm"}
    groups = [{"name": "mini", "profile": "mini", "items": "limit", "seed": seed,
               "tasks": {"A": [mmlu], "B": [arc], "AB": [mmlu, arc]}[tier]}]
    if "freeze" in lm_eval_lab.TIER_ROLE[tier]:
        groups.append({"name": "code_indic", "profile": "code_indic", "items": "spec", "seed": seed,
                       "tasks": [{"task": t, "num_fewshot": 5, "role": "freeze", "primary": "acc"} for t in MILU]})
    return groups


def run_score(monkeypatch, tier="A", merge_count=None):
    """A Team5Scorer of `tier` after score(), with lm-eval and the model replaced. `merge_count`: the pre-count and its
    file, as before_export() leaves them (None: it did not run, as when score() is called alone)."""
    monkeypatch.setattr(lm_eval_lab, "LabLM", StandInLM)
    monkeypatch.setattr(lm_eval_lab, "start_token", lambda *args: 1)
    monkeypatch.setattr(lm_eval_lab, "task_manager",
                        lambda *args, **kw: SimpleNamespace(all_tasks=["mmlu", *MILU, "arc_challenge"]))
    monkeypatch.setattr(lm_eval_lab, "evaluate_group", stand_in_evaluate_group)
    s = scorer()
    s.a.tier = tier
    s.m, s.art, s.rule, s.script_sha, s.unchecked = {"block_size": 512, "vocab_size": 131072}, None, "production", "0" * 64, []
    s.spec, s.spec_sha, s.task_dirs, s.setup_s = {}, "s" * 64, [], 0.0
    s.label = {"freeze": "freeze set (guard)", "diagnostic": "diagnostic"}
    s.groups = groups_for(tier)
    if merge_count is not None:
        s.merge_count, s.merge_count_path = merge_count
    records = s.score(torch.nn.Linear(1, 1), "cpu")
    return s, records


@pytest.fixture
def scored(monkeypatch):
    """A Tier A Team5Scorer after score(), with lm-eval and the model replaced."""
    return run_score(monkeypatch)


def test_score_keeps_the_guard_and_the_counts_per_group_and_in_total(capsys, scored):
    s, records = scored
    out = capsys.readouterr().out
    assert "encode fallbacks 2, truncated requests 18, boundary merges 0;" in out
    assert "GUARD pooled freeze-set accuracy 30.0 on 970 items, complete True, below the 22.2 floor False" in out
    doc = s.guard_doc
    assert doc["schema_version"] == "eval_lab_guard_v1" and doc["tier"] == "A" and doc["limit"] is None
    assert doc["guard"]["pooled"] == 30.0 and doc["guard"]["below_floor"] is False
    assert doc["groups"] == {
        "mini": {"encode_fallbacks": 0, "truncated_requests": 0, "requests_scored": 2280, "rows_scored": 570,
                 "boundary_merges": 0},
        "code_indic": {"encode_fallbacks": 2, "truncated_requests": 18, "requests_scored": 1600, "rows_scored": 400,
                       "boundary_merges": 0}}
    assert doc["counts"] == {"encode_fallbacks": 2, "truncated_requests": 18, "requests_scored": 3880,
                             "rows_scored": 970, "boundary_merges": 0}
    # the v1 records do not change: the counts are in guard.json only (Team 8's load_jsonl.py drops unknown fields)
    assert all("truncated_requests" not in r and "encode_fallbacks" not in r for r in records)


# ---- #2156: a boundary merge in a freeze-set run --------------------------------------------------------------------

def test_a_boundary_merge_in_a_freeze_set_run_is_refused(monkeypatch):
    """The guard compares the freeze set with a floor and a baseline scored by HFLM's joint tail. A request scored
    with the continuation's own ids instead (#2156; none on the 970 items with p1536) is another rule: not scored."""
    monkeypatch.setitem(ADDS, "milu_Tamil", (0, 5, 400, 100, 3))
    with pytest.raises(SystemExit, match="3 requests .* boundary"):
        run_score(monkeypatch)


def test_a_boundary_merge_in_tier_b_is_scored_and_counted(monkeypatch):
    monkeypatch.setitem(ADDS, "arc_challenge", (0, 0, 2000, 500, 4))
    s, records = run_score(monkeypatch, tier="B")
    assert records and s.guard_doc["guard"] is None
    assert s.guard_doc["counts"]["boundary_merges"] == 4 and s.guard_doc["groups"]["mini"]["boundary_merges"] == 4


# ---- the pre-count: before_export(), which run_lab_ckpt.py calls after check() (#2189 notes 1, 2 and 4) -------------
# A merge depends on the tokenizer, items, prompts and lm-eval, not on the checkpoint. before_export() counts them with a
# model-free LM before run_lab_ckpt.py exports anything, and keeps the count in HF_HOME, keyed by those inputs, so
# only the first checkpoint of a run pays for the count and a retry of a refused run stops without lm-eval.

def counting_group(calls):
    """evaluate_group as the pre-count sees it: lm-eval builds the requests and MergeCount counts them."""
    def run(lm, group, spec, tm, limit=None, verb="scoring"):
        calls.append((group["name"], verb))
        for e in group["tasks"]:
            lm.requests += ADDS[e["task"]][2]
            lm.boundary_merges += ADDS[e["task"]][4]
            yield e, None
    return run


def precount_scorer(monkeypatch, tmp_path, tier="A", **a):
    """A Team5Scorer ready for check() and before_export(): no run manifest, lm-eval replaced, HF_HOME in tmp_path."""
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setattr(lm_eval_lab, "task_manager",
                        lambda *args, **kw: SimpleNamespace(all_tasks=["mmlu", *MILU, "arc_challenge"]))
    calls = []
    monkeypatch.setattr(lm_eval_lab, "evaluate_group", counting_group(calls))
    s = scorer()
    s.a.tier, s.a.tokenizer_sha256, s.a.derived_from = tier, "e6b93a93" * 8, None
    s.a.eval_config = HERE.parent / "eval_lab_v1.yaml"
    vars(s.a).update(a)
    s.art, s.run_manifest = SimpleNamespace(tokenizer=None), None
    s.spec, s.spec_sha, s.script_sha, s.task_dirs = {}, "s" * 64, "0" * 64, []
    s.groups = groups_for(tier)
    return s, calls


def count_files(tmp_path):
    return sorted((tmp_path / "eval_lab_merge_counts").glob("*.json"))


def test_the_count_stops_a_freeze_set_run_before_the_export(monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(ADDS, "milu_Tamil", (0, 5, 400, 100, 3))
    s, calls = precount_scorer(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="3 requests .* boundary .*counted before scoring"):
        s.before_export()
    assert calls == [("mini", "counting"), ("code_indic", "counting")]
    assert "boundary merges before scoring: 3 of 3880 requests" in capsys.readouterr().out
    (path,) = count_files(tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "eval_lab_merge_count_v1"
    assert (doc["boundary_merges"], doc["requests"], doc["groups"]) == (3, 3880, {"mini": 0, "code_indic": 3})


def test_check_alone_never_builds_lm_eval_requests(monkeypatch, tmp_path):
    """check() is the run-manifest check, and other tools and tests call it alone. The count reads the benchmark
    datasets (and, without --offline, downloads them), so it runs only in before_export()."""
    monkeypatch.setitem(ADDS, "milu_Tamil", (0, 5, 400, 100, 3))
    s, calls = precount_scorer(monkeypatch, tmp_path)
    s.check({"env": {}})
    assert calls == [] and count_files(tmp_path) == [] and not hasattr(s, "merge_count")


def test_a_retry_reads_the_count_and_stops_without_lm_eval(monkeypatch, tmp_path, capsys):
    """Raghav's note 1: the watcher retries a failed score. The retry finds the count of the first attempt."""
    monkeypatch.setitem(ADDS, "milu_Tamil", (0, 5, 400, 100, 3))
    s, _ = precount_scorer(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        s.before_export()
    again, calls = precount_scorer(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="3 requests"):
        again.before_export()
    assert calls == [] and "read from" in capsys.readouterr().out


def test_with_no_merge_the_next_checkpoint_reuses_the_count(monkeypatch, tmp_path):
    s, calls = precount_scorer(monkeypatch, tmp_path)
    s.before_export()
    assert len(calls) == 2 and s.merge_count["boundary_merges"] == 0 and s.merge_count["requests"] == 3880
    nxt, calls = precount_scorer(monkeypatch, tmp_path)
    nxt.before_export()
    assert calls == [] and nxt.merge_count == s.merge_count and len(count_files(tmp_path)) == 1


@pytest.mark.parametrize("change", [{"limit": 2}, {"tokenizer_sha256": "15468e66" * 8}, {"tier": "AB"}])
def test_a_count_is_used_only_for_the_inputs_it_was_made_with(monkeypatch, tmp_path, change):
    s, _ = precount_scorer(monkeypatch, tmp_path)
    s.before_export()
    other, calls = precount_scorer(monkeypatch, tmp_path, **change)
    other.groups = groups_for(other.a.tier)
    other.before_export()
    assert calls and len(count_files(tmp_path)) == 2


@pytest.mark.parametrize("field", ["script_sha", "spec_sha"])
def test_a_new_script_or_spec_counts_again(monkeypatch, tmp_path, field):
    s, _ = precount_scorer(monkeypatch, tmp_path)
    s.before_export()
    other, calls = precount_scorer(monkeypatch, tmp_path)
    setattr(other, field, "f" * 64)
    other.before_export()
    assert calls and len(count_files(tmp_path)) == 2


def test_a_damaged_count_file_is_counted_again(monkeypatch, tmp_path):
    s, _ = precount_scorer(monkeypatch, tmp_path)
    s.before_export()
    (path,) = count_files(tmp_path)
    path.write_text("{not json", encoding="utf-8")
    again, calls = precount_scorer(monkeypatch, tmp_path)
    again.before_export()
    assert calls and json.loads(path.read_text(encoding="utf-8"))["requests"] == 3880


def test_tier_b_merges_are_counted_and_not_refused(monkeypatch, tmp_path):
    monkeypatch.setitem(ADDS, "arc_challenge", (0, 0, 2000, 500, 4))
    s, _ = precount_scorer(monkeypatch, tmp_path, tier="B")
    s.before_export()
    assert s.merge_count["boundary_merges"] == 4


def test_an_ab_run_stops_on_a_merge_in_a_diagnostic_task(monkeypatch, tmp_path):
    """Raghav's note 4: the count is per run, not per role, so a Tier AB run stops on a Tier B merge too (README)."""
    monkeypatch.setitem(ADDS, "arc_challenge", (0, 0, 2000, 500, 4))
    s, _ = precount_scorer(monkeypatch, tmp_path, tier="AB")
    with pytest.raises(SystemExit, match="4 requests .*tier AB"):
        s.before_export()


def test_scoring_that_differs_from_the_precount_is_refused_and_the_count_removed(monkeypatch, tmp_path):
    """The count file is a cache: if scoring counts other requests than it says, it is stale. A freeze-set run stops
    and the file goes, so the next run counts again."""
    path = tmp_path / "count.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="differ from the count made before scoring"):
        run_score(monkeypatch, merge_count=({"boundary_merges": 0, "requests": 3000}, path))
    assert not path.exists()


def test_tier_b_scoring_that_differs_from_the_precount_is_scored(monkeypatch, tmp_path, capsys):
    path = tmp_path / "count.json"
    path.write_text("{}", encoding="utf-8")
    s, records = run_score(monkeypatch, tier="B", merge_count=({"boundary_merges": 0, "requests": 1}, path))
    assert records and not path.exists() and "differ from the count made before scoring" in capsys.readouterr().out


def test_scoring_that_matches_the_precount_goes_on(monkeypatch, tmp_path):
    path = tmp_path / "count.json"
    path.write_text("{}", encoding="utf-8")
    s, records = run_score(monkeypatch, merge_count=({"boundary_merges": 0, "requests": 3880}, path))
    assert records and path.exists()


# ---- write_result: the guard file next to the result ------------------------------------------------------------

FACTS = {"model_revision": "ab" * 32, "checkpoint": {"run": "dryrun2-1234", "branch": "main", "step": 100}}


def test_the_guard_file_is_written_next_to_the_result_and_first(scored, tmp_path, monkeypatch):
    s, _ = scored
    order = []
    real = lm_eval_lab.atomic_write
    monkeypatch.setattr(lm_eval_lab, "atomic_write", lambda path, raw: (order.append(path.name), real(path, raw)))
    out = tmp_path / "res" / "step_000100.json"
    raw = b'{"records": []}\n'
    s.write_result(out, raw, FACTS)
    # a result file on disk means its guard file is there too (the watcher reads the result as the finished mark)
    assert order == ["step_000100.guard.json", "step_000100.json"]
    assert sorted(p.name for p in out.parent.iterdir()) == order    # no temporary file left
    assert out.read_bytes() == raw
    doc = json.loads(out.with_suffix(".guard.json").read_text(encoding="utf-8"))
    assert doc["result_sha256"] == hashlib.sha256(raw).hexdigest()
    assert doc["model_revision"] == FACTS["model_revision"] and doc["checkpoint"] == FACTS["checkpoint"]
    assert doc["guard"]["items"] == 970 and doc["counts"]["truncated_requests"] == 18


def test_minibench_keeps_the_same_atomic_write():
    """minibench_gguf.py and Team 12's minibench_vllm.py import atomic_write from minibench_lab."""
    import minibench_lab

    assert minibench_lab.atomic_write is lm_eval_lab.atomic_write
