"""What a .gguf file says about itself, read from its header without loading the model.

A GGUF file starts with `GGUF`, a version, the number of tensors and the number of key/value pairs; the pairs come first and the tensors after. The pairs
the node wants (architecture, name, size label, quantisation, context length, layers, experts) sit before the tokenizer's big arrays, so the reader stops at
the first `tokenizer.` key: a 25 GB file costs a few hundred KB of reading. Nothing here runs the file, loads it or writes anything; a file that is not a
GGUF, is cut short or lies about its sizes gives `{"ok": False, "why": ...}`, never an exception.
"""
from __future__ import annotations

import struct
from pathlib import Path

MAGIC = b"GGUF"
MAX_HEADER_BYTES = 16 * 1024 * 1024          # a header that needs more than this to reach the wanted keys is not read any further
MAX_KEYS = 100_000
MAX_STRING = 1024 * 1024
MAX_ITEMS = 4_000_000                        # items of one array we are willing to step over

_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}        # value type -> size in bytes
_STRUCT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9

# llama.cpp's general.file_type (LLAMA_FTYPE_*), as the names people use for quantisations
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
              15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
              25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE"}


class _Short(Exception):
    pass


class _Reader:
    def __init__(self, f):
        self.f, self.used = f, 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.used + n > MAX_HEADER_BYTES:
            raise _Short("the header is larger than the node reads")
        data = self.f.read(n)
        if len(data) != n:
            raise _Short("the file ends inside its header")
        self.used += n
        return data

    def skip(self, n: int) -> None:
        if n < 0 or self.used + n > MAX_HEADER_BYTES:
            raise _Short("the header is larger than the node reads")
        self.f.seek(n, 1)
        self.used += n

    def number(self, vtype: int):
        return struct.unpack(_STRUCT[vtype], self.take(_FIXED[vtype]))[0]

    def string(self) -> str:
        n = struct.unpack("<Q", self.take(8))[0]
        if n > MAX_STRING:
            raise _Short("a text in the header is too long")
        return self.take(n).decode("utf-8", "replace")

    def skip_value(self, vtype: int) -> None:
        if vtype in _FIXED:
            self.skip(_FIXED[vtype])
        elif vtype == _STRING:
            n = struct.unpack("<Q", self.take(8))[0]
            self.skip(n)
        elif vtype == _ARRAY:
            etype, count = struct.unpack("<IQ", self.take(12))
            if count > MAX_ITEMS:
                raise _Short("an array in the header is too long")
            if etype in _FIXED:
                self.skip(_FIXED[etype] * count)
            elif etype == _STRING:
                for _ in range(count):
                    self.skip(struct.unpack("<Q", self.take(8))[0])
            else:
                raise _Short("an array of an unknown kind")
        else:
            raise _Short("a value of an unknown kind")

    def value(self, vtype: int):
        if vtype in _FIXED:
            return self.number(vtype)
        if vtype == _STRING:
            return self.string()
        self.skip_value(vtype)
        return None


def read_header(path: str | Path) -> dict:
    """{"ok": True, "architecture", "name", "size_label", "quant", "context_length", "layers", "experts", "mtp_layers", "version"} (a key the file lacks is None),
    or {"ok": False, "why": "..."}."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != MAGIC:
                return {"ok": False, "why": "not a GGUF file"}
            rd = _Reader(f)
            version, _tensors, count = struct.unpack("<IQQ", rd.take(20))
            if version not in (1, 2, 3):
                return {"ok": False, "why": f"GGUF version {version} is not one the node knows"}
            if count > MAX_KEYS:
                return {"ok": False, "why": "the header claims too many keys"}
            found: dict[str, object] = {}
            for _ in range(count):
                key = rd.string()
                if key.startswith("tokenizer."):
                    break                                       # everything wanted comes before the tokenizer
                vtype = struct.unpack("<I", rd.take(4))[0]
                value = rd.value(vtype)
                if value is not None:
                    found[key] = value
    except _Short as e:
        return {"ok": False, "why": str(e)}
    except (OSError, struct.error) as e:
        return {"ok": False, "why": f"could not read the header: {e}"}
    arch = found.get("general.architecture") if isinstance(found.get("general.architecture"), str) else None
    ftype = found.get("general.file_type")
    return {"ok": True, "version": version, "architecture": arch, "name": found.get("general.name"), "size_label": found.get("general.size_label"),
            "quant": (FILE_TYPES.get(ftype, f"file_type {ftype}") if isinstance(ftype, int) else None),
            "context_length": found.get(f"{arch}.context_length") if arch else None,
            "layers": found.get(f"{arch}.block_count") if arch else None,
            "experts": found.get(f"{arch}.expert_count") if arch else None,
            "mtp_layers": found.get(f"{arch}.nextn_predict_layers") if arch else None}      # extra layers that predict the next tokens (a multi-token-prediction head)
