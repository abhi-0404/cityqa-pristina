import importlib.util
import struct
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_model", Path(__file__).resolve().parents[1] / "scripts" / "check_model.py")
check_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_model)


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _gguf(path: Path, tensors: list[list[int]]) -> Path:
    kv = [
        _s("general.architecture") + struct.pack("<I", 8) + _s("toy"),
        _s("tokenizer.scores") + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<3f", 0.1, 0.2, 0.3),
        _s("tokenizer.tokens") + struct.pack("<IIQ", 9, 8, 2) + _s("a") + _s("b"),
    ]
    body = b"".join(kv)
    for i, dims in enumerate(tensors):
        body += _s(f"t{i}") + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        body += struct.pack("<IQ", 0, 0)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + body + b"\0" * 64)
    return path


def test_counts_every_tensor(tmp_path):
    total, meta = check_model.count_parameters(_gguf(tmp_path / "m.gguf", [[1000, 2000], [5000]]))
    assert total == 2_005_000
    assert meta["general.architecture"] == "toy"


def test_refuses_over_limit(tmp_path, capsys):
    p = _gguf(tmp_path / "m.gguf", [[1000, 2000]])
    assert check_model.main([str(p), "--limit", "1e6"]) == 4
    assert "over the" in capsys.readouterr().err
    assert check_model.main([str(p)]) == 0


def test_not_gguf_is_an_error(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"nope")
    assert check_model.main([str(p)]) == 4
    assert check_model.main([str(tmp_path / "missing.gguf")]) == 4


def test_truncated_file_is_an_error(tmp_path):
    p = _gguf(tmp_path / "m.gguf", [[10, 10]])
    p.write_bytes(p.read_bytes()[:-64])
    assert check_model.main([str(p)]) == 4
