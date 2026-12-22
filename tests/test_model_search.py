"""Looking for model files and reading what their headers say: a GGUF header (architecture, quantisation, context), found down a few levels of folders, remembered per file."""
import struct

import pytest

from ainode import modelsearch
from ainode.config import ConfigError, load_config
from ainode.gguf import MAX_HEADER_BYTES, read_header
from ainode.modelsearch import HeaderCache, search

from conftest import write_config

U32, STR, ARR = 4, 8, 9


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _kv(key: str, vtype: int, value) -> bytes:
    body = struct.pack("<I", value) if vtype == U32 else _str(value)
    return _str(key) + struct.pack("<I", vtype) + body


def make_gguf(path, arch="llama", ftype=15, extra_before=b"", n_extra=0, tokenizer=True, version=3, name="Test Model", extra_after=b"", n_after=0,
               n_tokens_real=5):
    """A small but valid GGUF: wanted keys, optionally something before them, then a tokenizer array that a reader must not walk through; `extra_after` (with
    `n_after` keys) is written after the tokenizer, as some real files do."""
    keys = [_kv("general.architecture", STR, arch), _kv("general.name", STR, name), _kv("general.file_type", U32, ftype),
            _kv(f"{arch}.context_length", U32, 32768), _kv(f"{arch}.block_count", U32, 40), _kv(f"{arch}.expert_count", U32, 8)]
    body = extra_before + b"".join(keys)
    count = len(keys) + n_extra
    if tokenizer == "real":
        # what real files carry: a scalar, a long array of texts, an array of numbers (n_tokens texts of a few bytes each)
        n_tokens = n_tokens_real
        body += _str("tokenizer.ggml.model") + struct.pack("<I", STR) + _str("gpt2")
        body += _str("tokenizer.ggml.tokens") + struct.pack("<I", ARR) + struct.pack("<IQ", STR, n_tokens) + b"".join(_str(f"tok{i}") for i in range(n_tokens))
        body += _str("tokenizer.ggml.token_type") + struct.pack("<I", ARR) + struct.pack("<IQ", U32, n_tokens) + struct.pack(f"<{n_tokens}I", *([1] * n_tokens))
        count += 3
    elif tokenizer:
        # a string array with a huge count and no data behind it: reading it would run off the end of the file
        body += _str("tokenizer.ggml.tokens") + struct.pack("<I", ARR) + struct.pack("<IQ", STR, 10**9)
        count += 1
    body += extra_after
    count += n_after
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", version, 0, count) + body)
    return path


# ── the header ──────────────────────────────────────────────────────────────────────────────────────
def test_reads_what_the_header_says_and_stops_at_the_tokenizer(tmp_path):
    h = read_header(make_gguf(tmp_path / "a.gguf"))
    assert h == {"ok": True, "version": 3, "architecture": "llama", "name": "Test Model", "size_label": None, "quant": "Q4_K_M",
                 "context_length": 32768, "layers": 40, "experts": 8, "mtp_layers": None}


def test_steps_over_values_it_does_not_want(tmp_path):
    tags = _str("general.tags") + struct.pack("<I", ARR) + struct.pack("<IQ", STR, 2) + _str("a") + _str("bb")
    nums = _str("general.x") + struct.pack("<I", ARR) + struct.pack("<IQ", U32, 3) + struct.pack("<3I", 1, 2, 3)
    h = read_header(make_gguf(tmp_path / "a.gguf", extra_before=tags + nums, n_extra=2))
    assert h["ok"] and h["architecture"] == "llama" and h["context_length"] == 32768


def test_an_architecture_the_node_does_not_list_is_still_reported(tmp_path):
    h = read_header(make_gguf(tmp_path / "f.gguf", arch="flint", ftype=99))
    assert h["architecture"] == "flint" and h["quant"] == "file_type 99" and h["context_length"] == 32768


@pytest.mark.parametrize("content,why", [
    (b"", "not a GGUF"), (b"hello world, not a model", "not a GGUF"),
    (b"GGUF" + struct.pack("<IQQ", 9, 0, 1), "version 9"),
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 10**9), "too many keys"),
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 5) + b"ab", "ends inside"),
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 10**12), "too long"),
])
def test_a_file_that_is_not_a_gguf_or_lies_gives_a_reason_not_an_error(tmp_path, content, why):
    p = tmp_path / "bad.gguf"
    p.write_bytes(content)
    h = read_header(p)
    assert h["ok"] is False and why in h["why"]


def test_a_missing_file_gives_a_reason(tmp_path):
    assert read_header(tmp_path / "nope.gguf")["ok"] is False


def test_the_reader_never_reads_more_than_its_limit(tmp_path):
    big = _str("general.blob") + struct.pack("<I", ARR) + struct.pack("<IQ", 10, 3_000_000)     # three million 8-byte numbers: more than the limit
    p = tmp_path / "big.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + big)
    assert "larger than the node reads" in read_header(p)["why"]


# ── the search ──────────────────────────────────────────────────────────────────────────────────────
def names(result):
    return sorted(m["file"] for m in result["models"])


def test_finds_models_down_to_the_depth_and_no_further(tmp_path):
    for rel in ("top.gguf", "one/a.gguf", "one/two/b.gguf", "one/two/three/c.gguf"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        make_gguf(tmp_path / rel)
    cache = HeaderCache(None)
    assert names(search([(str(tmp_path), "config")], 2, cache, {})) == ["a.gguf", "b.gguf", "top.gguf"]
    assert names(search([(str(tmp_path), "config")], 0, cache, {})) == ["top.gguf"]


def test_skips_hidden_folders_the_trash_links_and_partial_downloads(tmp_path):
    make_gguf(tmp_path / "ok.gguf")
    for d in (".hidden", "_to_delete"):
        (tmp_path / d).mkdir()
        make_gguf(tmp_path / d / "x.gguf")
    elsewhere = tmp_path.parent / (tmp_path.name + "-elsewhere")
    elsewhere.mkdir()
    make_gguf(elsewhere / "linked.gguf")
    (tmp_path / "link").symlink_to(elsewhere, target_is_directory=True)
    (tmp_path / "half.gguf.part").write_bytes(b"GGUF")
    assert names(search([(str(tmp_path), "config")], 3, HeaderCache(None), {})) == ["ok.gguf"]


def test_a_split_model_is_one_entry_described_by_its_first_part(tmp_path):
    make_gguf(tmp_path / "big-00001-of-00002.gguf")
    (tmp_path / "big-00002-of-00002.gguf").write_bytes(b"x" * 1000)
    r = search([(str(tmp_path), "config")], 1, HeaderCache(None), {})
    assert len(r["models"]) == 1 and r["models"][0]["shards"] == 2 and r["models"][0]["file"] == "big-00001-of-00002.gguf" and r["models"][0]["architecture"] == "llama"


def test_says_which_presets_use_a_model_and_marks_unreadable_files(tmp_path):
    make_gguf(tmp_path / "used.gguf")
    (tmp_path / "broken.gguf").write_bytes(b"nope")
    r = search([(str(tmp_path), "preset")], 1, HeaderCache(None), {str((tmp_path / "used.gguf").resolve()): {"p1"}})
    by = {m["file"]: m for m in r["models"]}
    assert by["used.gguf"]["used_by"] == ["p1"] and by["used.gguf"]["in_preset_folder"] is True
    assert by["broken.gguf"]["header_ok"] is False and by["broken.gguf"]["header_why"] == "not a GGUF file" and by["broken.gguf"]["architecture"] is None
    assert r["folders"] == [{"path": str(tmp_path), "from": "preset", "readable": True}]


def test_a_folder_inside_another_root_does_not_list_its_models_twice(tmp_path):
    (tmp_path / "sub").mkdir()
    make_gguf(tmp_path / "sub" / "m.gguf")
    r = search([(str(tmp_path), "preset"), (str(tmp_path / "sub"), "config")], 3, HeaderCache(None), {})
    assert names(r) == ["m.gguf"] and len(r["folders"]) == 2


def test_a_folder_that_cannot_be_read_is_reported(tmp_path):
    r = search([(str(tmp_path / "missing"), "config")], 3, HeaderCache(None), {})
    assert r["models"] == [] and r["folders"][0]["readable"] is False


def test_headers_are_read_once_and_again_when_the_file_changes(tmp_path):
    calls = []

    def reader(path):
        calls.append(path)
        return {"ok": True, "architecture": "llama", "mtp_layers": None}
    f = tmp_path / "m.gguf"
    f.write_bytes(b"1234")
    cache = HeaderCache(tmp_path / "cache.json", reader)
    search([(str(tmp_path), "config")], 1, cache, {})
    search([(str(tmp_path), "config")], 1, cache, {})
    assert len(calls) == 1
    again = HeaderCache(tmp_path / "cache.json", reader)                       # a restart: the answer comes from the file
    search([(str(tmp_path), "config")], 1, again, {})
    assert len(calls) == 1
    f.write_bytes(b"12345678")
    search([(str(tmp_path), "config")], 1, again, {})
    assert len(calls) == 2


def test_the_cache_forgets_files_that_are_gone(tmp_path):
    cache = HeaderCache(tmp_path / "cache.json", lambda p: {"ok": True})
    (tmp_path / "a.gguf").write_bytes(b"1")
    (tmp_path / "b.gguf").write_bytes(b"2")
    search([(str(tmp_path), "config")], 1, cache, {})
    (tmp_path / "b.gguf").unlink()
    search([(str(tmp_path), "config")], 1, HeaderCache(tmp_path / "cache.json", lambda p: {"ok": True}), {})
    assert list(__import__("json").loads((tmp_path / "cache.json").read_text())) == [str(tmp_path / "a.gguf")]


def test_a_search_with_too_many_files_is_cut_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(modelsearch, "MAX_FILES", 2)
    for i in range(4):
        (tmp_path / f"m{i}.gguf").write_bytes(b"x")
    r = search([(str(tmp_path), "config")], 1, HeaderCache(None, lambda p: {"ok": True}), {})
    assert len(r["models"]) == 2 and r["truncated"] is True


# ── the action and the settings ─────────────────────────────────────────────────────────────────────
def test_model_search_covers_preset_folders_and_model_folders(make_service, tmp_path):
    (tmp_path / "models").mkdir(exist_ok=True)
    extra = tmp_path / "more"
    (extra / "deep").mkdir(parents=True)
    make_gguf(extra / "deep" / "other.gguf", arch="qwen3moe")
    svc = make_service(model_folders=[str(extra)])
    mine = svc.presets["example-model"].file                                   # the file the example preset loads: the test gives it a real header
    make_gguf(tmp_path / "models" / mine)
    r = svc.dispatch("model_search", {}, "test")
    by = {m["file"]: m for m in r["models"]}
    assert by["other.gguf"]["architecture"] == "qwen3moe" and by["other.gguf"]["in_preset_folder"] is False
    assert by[mine]["used_by"] == ["example-model"] and by[mine]["in_preset_folder"] is True and by[mine]["architecture"] == "llama"
    assert {f["from"] for f in r["folders"]} == {"preset", "config"}


def test_model_search_works_without_any_setting(make_service, tmp_path):
    r = make_service().dispatch("model_search", {}, "test")
    assert [f["from"] for f in r["folders"]] == ["preset"]


@pytest.mark.parametrize("key,value,text", [
    ("model_folders", "/mnt/models", "model_folders"), ("model_folders", ["relative/path"], "model_folders"), ("model_folders", ["/a/../b"], "model_folders"),
    ("model_search_depth", 7, "model_search_depth"), ("model_search_depth", True, "model_search_depth"), ("model_search_depth", "3", "model_search_depth"),
    ("model_headers_file", "../x.json", "model_headers_file"),
])
def test_the_search_settings_are_checked(tmp_path, key, value, text):
    with pytest.raises(ConfigError, match=text):
        load_config(write_config(tmp_path, **{key: value}))


def test_the_search_settings_have_sensible_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path))
    assert cfg.model_folders == () and cfg.model_search_depth == 3 and cfg.model_headers_file.name == "model_headers.json"


@pytest.mark.parametrize("file,quant", [("Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf", "IQ3_S"), ("flint-UD-Q4_K_XL.gguf", "Q4_K_XL"), ("m-Q4_K_M.gguf", "Q4_K_M"),
                                         ("m-q8_0.gguf", "Q8_0"), ("model-BF16.gguf", "BF16"), ("Ornith-3bit.gguf", None), ("MQ4_K.gguf", None)])
def test_the_quantisation_a_file_name_states(file, quant):
    assert modelsearch.quant_in_name(file) == quant


def test_the_name_wins_over_a_generic_file_type_in_the_header(tmp_path):
    make_gguf(tmp_path / "x-IQ3_S.gguf", ftype=32)                                 # the header says BF16, the name says IQ3_S
    make_gguf(tmp_path / "plain.gguf", ftype=15)
    by = {m["file"]: m for m in search([(str(tmp_path), "config")], 0, HeaderCache(None), {})["models"]}
    assert by["x-IQ3_S.gguf"]["quant"] == "IQ3_S" and by["x-IQ3_S.gguf"]["quant_header"] == "BF16"
    assert by["plain.gguf"]["quant"] == "Q4_K_M" and "quant_header" not in by["plain.gguf"]


def test_keys_written_after_the_tokenizer_are_read_too(tmp_path):
    """Some real files write general.file_type and <arch>.nextn_predict_layers after the tokenizer: stopping there lost both (08/12)."""
    after = _kv("qwen35.nextn_predict_layers", U32, 1)
    f = make_gguf(tmp_path / "a.gguf", arch="qwen35", ftype=26, tokenizer="real", extra_after=after, n_after=1)
    h = read_header(f)
    assert h["ok"] and h["mtp_layers"] == 1 and h["quant"] == "IQ3_S" and h["layers"] == 40


def test_a_tokenizer_with_a_real_sized_vocabulary_is_stepped_over(tmp_path):
    f = make_gguf(tmp_path / "big.gguf", arch="qwen35", tokenizer="real", n_tokens_real=300_000, extra_after=_kv("qwen35.nextn_predict_layers", U32, 1), n_after=1)
    h = read_header(f)
    assert h["ok"] and h["mtp_layers"] == 1 and h["architecture"] == "qwen35"


def test_a_tokenizer_that_cannot_be_stepped_over_still_gives_what_came_before(tmp_path):
    h = read_header(make_gguf(tmp_path / "x.gguf", extra_after=_kv("llama.nextn_predict_layers", U32, 1), n_after=1))      # the fake tokenizer claims 10**9 texts
    assert h["ok"] and h["quant"] == "Q4_K_M" and h["context_length"] == 32768 and h["mtp_layers"] is None


def test_a_file_cut_short_inside_the_tokenizer_gives_what_came_before(tmp_path):
    f = make_gguf(tmp_path / "c.gguf", tokenizer="real", n_tokens_real=1000)
    f.write_bytes(f.read_bytes()[:-3000])
    h = read_header(f)
    assert h["ok"] and h["quant"] == "Q4_K_M" and h["layers"] == 40
