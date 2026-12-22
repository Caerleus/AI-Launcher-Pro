"""node_benchmark_start / benchmark_results: speed test of a loaded model and the file of results. The server answers are shaped like llama-server's."""
import json

import pytest

from ainode import benchmark
from ainode.service import ActionFailed, BadArguments, BusyError

from conftest import FakeExecutor, ok
from test_second_slice import running

IDLE = json.dumps([{"id": 0, "n_ctx": 4096, "is_processing": False}])
BUSY = json.dumps([{"id": 0, "n_ctx": 4096, "is_processing": True}])


def completion(prompt_n=512, gen_n=128, pp=900.5, gp=42.25):
    return json.dumps({"content": "x", "timings": {"prompt_n": prompt_n, "prompt_ms": 1.0, "prompt_per_second": pp, "predicted_n": gen_n, "predicted_ms": 1.0, "predicted_per_second": gp}})


def reader(slots=IDLE):
    answers = {"/health": (200, "{}"), "/slots": (200, slots)}
    return lambda host, port, path, timeout=3.0: answers.get(path)


class Poster:
    def __init__(self, replies=None, tokens_per_ten=10):
        self.calls, self.replies = [], list(replies or [])
        self.tokens_per_ten = tokens_per_ten

    def __call__(self, host, port, path, payload, timeout=30.0):
        self.calls.append((path, payload, timeout))
        if path == "/tokenize":
            return 200, json.dumps({"tokens": list(range(self.tokens_per_ten))})
        return self.replies.pop(0) if self.replies else (200, completion())


def finish(svc, started):
    return svc.jobs.result(started["job_id"], 10)


# ── pieces ────────────────────────────────────────────────────────────────────────────────────────
def test_the_timings_of_one_answer_are_read_and_a_server_without_them_is_refused():
    assert benchmark.parse_timings(completion()) == {"prompt_tokens": 512, "generated_tokens": 128, "prefill_tps": 900.5, "generation_tps": 42.25}
    assert benchmark.parse_timings('{"content": "x"}') is None and benchmark.parse_timings("nope") is None and benchmark.parse_timings('{"timings": {"prompt_n": 1}}') is None


@pytest.mark.parametrize("args", [(8, 128, 2, None), (512, 0, 2, None), (512, 5000, 2, None), (512, 128, 0, None), (512, 128, 9, None), (4000, 200, 1, 4096), (True, 128, 2, None)])
def test_impossible_arguments_are_refused(args):
    with pytest.raises(benchmark.BenchmarkError):
        benchmark.check_arguments(*args)


def test_the_filler_is_sized_by_what_the_tokenizer_said():
    assert len(benchmark.build_prompt(100, 1.0)) == len(benchmark.FILLER) * 100 and len(benchmark.build_prompt(100, 2.0)) == len(benchmark.FILLER) * 50


def test_the_median_of_the_runs_is_reported_and_each_prompt_differs():
    post = Poster([(200, completion(pp=100.0, gp=10.0)), (200, completion(pp=300.0, gp=30.0)), (200, completion(pp=200.0, gp=20.0))])
    out = benchmark.run(post, "h", 1, 512, 128, 3)
    assert out["prefill_tps"] == 200.0 and out["generation_tps"] == 20.0 and len(out["runs"]) == 3
    prompts = [c[1]["prompt"] for c in post.calls if c[0] == "/completion"]
    assert len(set(prompts)) == 3 and all(c[1]["cache_prompt"] is False and c[1]["temperature"] == 0 for c in post.calls if c[0] == "/completion")


def test_results_file_skips_damaged_lines_and_the_table_keeps_the_newest_of_each_kind(tmp_path):
    f = tmp_path / "b.jsonl"
    r = benchmark.Results(f)
    r.add({"preset": "a", "gpus": ["0"], "requested_prompt_tokens": 512, "requested_generate_tokens": 128, "prefill_tps": 1.0, "generation_tps": 10.0})
    with f.open("a") as h:
        h.write("not json\n[1,2]\n{\"no\": \"preset\"}\n")
    r.add({"preset": "a", "gpus": ["0"], "requested_prompt_tokens": 512, "requested_generate_tokens": 128, "prefill_tps": 2.0, "generation_tps": 20.0})
    r.add({"preset": "b", "gpus": ["1"], "requested_prompt_tokens": 512, "requested_generate_tokens": 128, "prefill_tps": 3.0, "generation_tps": 30.0})
    rows = r.read()
    assert len(rows) == 3
    t = benchmark.table(rows)
    assert [(x["preset"], x["generation_tps"]) for x in t] == [("b", 30.0), ("a", 20.0)]
    assert benchmark.Results(tmp_path / "none.jsonl").read() == []


# ── the actions ───────────────────────────────────────────────────────────────────────────────────
def test_a_benchmark_runs_as_a_job_and_the_result_is_kept(make_service):
    post = Poster()
    svc = make_service(executor=running(), http_reader=reader(), http_poster=post)
    done = finish(svc, svc.dispatch("node_benchmark_start", {"preset": "example-model", "prompt_tokens": 512, "generate_tokens": 128, "repeats": 2}, "t"))
    assert done["state"] == "done", done
    res = done["result"]
    assert res["preset"] == "example-model" and res["prefill_tps"] == 900.5 and res["generation_tps"] == 42.25 and res["context"] == 4096 and res["gpus"]
    out = svc.dispatch("benchmark_results", {}, "t")
    assert len(out["results"]) == 1 and out["table"][0]["generation_tps"] == 42.25
    assert svc.dispatch("benchmark_results", {"preset": "other"}, "t") == {"results": [], "total": 0, "table": []}


def test_a_preset_that_is_not_loaded_is_refused(make_service):
    svc = make_service(executor=FakeExecutor(), http_reader=reader(), http_poster=Poster())
    with pytest.raises(ActionFailed, match="not loaded"):
        svc.dispatch("node_benchmark_start", {"preset": "example-model"}, "t")


def test_a_busy_model_and_a_test_that_does_not_fit_are_refused_before_anything_is_sent(make_service):
    post = Poster()
    svc = make_service(executor=running(), http_reader=reader(BUSY), http_poster=post)
    with pytest.raises(BusyError, match="idle"):
        svc.dispatch("node_benchmark_start", {"preset": "example-model"}, "t")
    svc = make_service(executor=running(), http_reader=reader(), http_poster=post)
    with pytest.raises(BadArguments, match="context"):
        svc.dispatch("node_benchmark_start", {"preset": "example-model", "prompt_tokens": 4000, "generate_tokens": 500}, "t")
    assert post.calls == []


def test_a_failing_server_ends_the_job_as_failed_and_frees_the_lock(make_service):
    svc = make_service(executor=running(), http_reader=reader(), http_poster=Poster([(500, "")]))
    done = finish(svc, svc.dispatch("node_benchmark_start", {"preset": "example-model", "repeats": 1}, "t"))
    assert done["state"] == "failed" and "HTTP 500" in done["error"] and svc.benchmarks.read() == []
    again = finish(svc, svc.dispatch("node_benchmark_start", {"preset": "example-model", "repeats": 1}, "t"))
    assert again["state"] == "done"


def test_only_one_test_runs_at_a_time(make_service):
    svc = make_service(executor=running(), http_reader=reader(), http_poster=Poster())
    assert svc._bench_lock.acquire(blocking=False)
    with pytest.raises(BusyError, match="another speed test"):
        svc.dispatch("node_benchmark_start", {"preset": "example-model"}, "t")


def test_the_start_is_level_1_and_the_results_are_level_0(make_service):
    svc = make_service(executor=running(), http_reader=reader(), http_poster=Poster(), mode="read_only")
    from ainode.service import PermissionDenied
    with pytest.raises(PermissionDenied):
        svc.dispatch("node_benchmark_start", {"preset": "example-model"}, "t")
    assert svc.dispatch("benchmark_results", {}, "t")["results"] == []


# ── the expert cache of tandem (counters in the file named by LLAMA_MOE_STATS_FILE) ──────────────
STATS = '{"t": 1.0, "cpu_job_us": 0, "hits": %d, "misses": %d, "calls": 3}'


def test_the_last_line_of_a_stats_file_is_read_and_anything_else_is_not_a_reading():
    assert benchmark.parse_stats(STATS % (5, 7) + "\n") == (5, 7)
    assert benchmark.parse_stats(STATS % (1, 1) + "\n" + STATS % (9, 4) + "\n\n") == (9, 4)
    for bad in ("", "nope", '{"hits": 1}', '{"hits": "1", "misses": 2}', '{"hits": -1, "misses": 2}', '{"hits": true, "misses": 2}', "[1]"):
        assert benchmark.parse_stats(bad) is None


def test_the_hit_rate_is_the_difference_between_two_readings_and_never_a_guess():
    assert benchmark.cache_rate((100, 100), (130, 110)) == {"hits": 30, "misses": 10, "hit_rate": 0.75}
    assert benchmark.cache_rate(None, (1, 1)) is None and benchmark.cache_rate((1, 1), None) is None
    assert benchmark.cache_rate((50, 50), (10, 10)) is None      # the engine restarted: the counters went backwards
    assert benchmark.cache_rate((5, 5), (5, 5)) is None          # nothing was counted


def stats_executor(path="/tmp/moe_stats.json", env=True):
    readings = [STATS % (1000, 1000), STATS % (1300, 1100)]
    base = running()

    def handler(argv):
        if argv[:2] == ("docker", "inspect") and "{{range .Config.Env}}" in argv[3]:
            return ok(argv, f"PATH=/bin\nLLAMA_MOE_STATS_FILE={path}\n" if env else "PATH=/bin\n")
        if argv[:2] == ("docker", "exec"):
            assert argv[-4:] == ("-n", "1", "--", path)
            return ok(argv, readings.pop(0) + "\n")
        return base.handler(argv)
    return FakeExecutor(handler=handler)


def test_a_preset_with_a_stats_file_gets_its_cache_hit_rate_in_the_result(make_service, monkeypatch):
    monkeypatch.setattr(benchmark, "SETTLE", 0)
    svc = make_service(executor=stats_executor(), http_reader=reader(), http_poster=Poster())
    done = finish(svc, svc.dispatch("node_benchmark_start", {"preset": "example-model", "prompt_tokens": 512, "generate_tokens": 128, "repeats": 1}, "t"))
    assert done["state"] == "done", done
    assert done["result"]["moe_cache"] == {"hits": 300, "misses": 100, "hit_rate": 0.75}
    assert svc.dispatch("benchmark_results", {}, "t")["table"][0]["moe_cache"]["hit_rate"] == 0.75


def test_without_the_variable_the_test_runs_and_has_no_cache_figure(make_service, monkeypatch):
    monkeypatch.setattr(benchmark, "SETTLE", 0)
    ex = stats_executor(env=False)
    svc = make_service(executor=ex, http_reader=reader(), http_poster=Poster())
    done = finish(svc, svc.dispatch("node_benchmark_start", {"preset": "example-model", "prompt_tokens": 512, "generate_tokens": 128, "repeats": 1}, "t"))
    assert done["state"] == "done" and "moe_cache" not in done["result"]
    assert not any(c[:2] == ("docker", "exec") for c in ex.calls)
