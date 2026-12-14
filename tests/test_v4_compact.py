"""Isolated, invented three-recording fixture. No production paths or clients."""

from pathlib import Path

import numpy as np
import pytest
from test_timed_teacher import synthetic_recursive_bundle

# Imported fixtures must remain visible to pytest.
__all__ = ["synthetic_recursive_bundle"]
from trueskate_ai.idm import timed_dataset as td


@pytest.fixture(autouse=True)
def verify_union(monkeypatch):
    monkeypatch.setenv("TRUESKATE_COMPACT_UNIQUE_CHECKS", "1")


def test_both_versions_are_identical(synthetic_recursive_bundle, monkeypatch):
    manifest = synthetic_recursive_bundle
    results = []
    trees = []
    for mode in ("0", "1"):
        out = manifest.parent / ("packed-" + mode)
        monkeypatch.setenv("TRUESKATE_COMPACT_UNIQUE_CHECKS", mode)
        report = td.compact_bundle(manifest, out)
        assert report["bundle"] == td.load_bundle(out / "bundle.json")[0]
        results.append(report)
        trees.append(
            {p.relative_to(out): td.file_hash(p) for p in out.rglob("*") if p.is_file()}
        )
    assert results[0] == results[1] and trees[0] == trees[1]


def test_substituted_destination_before_comparison(
    synthetic_recursive_bundle, monkeypatch
):
    manifest = synthetic_recursive_bundle
    marker = []
    real = np.memmap.flush
    out = manifest.parent / "compact-synthetic"

    def replace_after_flush(arr, *args, **kwargs):
        result = real(arr, *args, **kwargs)
        path = Path(arr.filename)
        if not marker and path.name == "frames.npy" and path.parent.name == "000000":
            assert (
                path.resolve().is_relative_to(manifest.parent.resolve())
                and path.stat().st_size < 14_000_000
            )
            data = np.load(path, allow_pickle=False)
            data[0, 0, 0, 0] ^= np.uint8(1)
            replacement = path.with_name("other-fixture.npy")
            np.save(replacement, data)
            replacement.replace(path)
            marker.append(1)
        return result

    monkeypatch.setattr(np.memmap, "flush", replace_after_flush)
    with pytest.raises(ValueError, match="identity changed"):
        td.compact_bundle(manifest, out)
    assert not out.exists()
    assert marker == [1]


@pytest.mark.parametrize(
    "point",
    [
        "source-clock",
        "source-manifest",
        "source-catalogue",
        "source-labels",
        "output-clock",
        "output-manifest",
        "output-catalogue",
        "output-labels",
        "source-exposure",
        "output-exposure",
        "source-contamination",
        "output-contamination",
    ],
)
def test_retained_identities(synthetic_recursive_bundle, monkeypatch, point):
    manifest = synthetic_recursive_bundle
    base = manifest.parent.resolve()
    seen = []
    original = td.load_bundle
    expected = "identity changed"
    if point.endswith(("-exposure", "-contamination")):
        expected = "contamination|exposure"

    def replace_after_checked(index, *args, **kwargs):
        result = original(index, *args, **kwargs)
        when, what = point.split("-")
        if (index == manifest) == (when == "source"):
            assert index.resolve().is_relative_to(base) and not seen
            folder = index.parent
            row = result[1][0][0]
            if what in ("exposure", "contamination"):
                name = (
                    "timed-test-exposure.json"
                    if what == "exposure"
                    else next(iter(td.MARKERS))
                )
                (folder / name).touch(exist_ok=False)
            else:
                target = {
                    "clock": folder / row["pts"],
                    "manifest": index,
                    "catalogue": folder / "skateboards.json",
                    "labels": folder / row["labels"],
                }[what]
                # Even byte-identical replacement must lose its old identity.
                assert (
                    target.resolve().is_relative_to(base)
                    and target.stat().st_size < 200000
                )
                tmp = target.with_name("substituted-fixture")
                tmp.write_bytes(target.read_bytes())
                tmp.replace(target)
            seen.append(point)
        return result

    monkeypatch.setattr(td, "load_bundle", replace_after_checked)
    out = base / "packed-synthetic"
    with pytest.raises(ValueError, match=expected):
        td.compact_bundle(manifest, out)
    assert seen == [point] and not out.exists()


def test_pixel_change_after_flush_before_compare(
    synthetic_recursive_bundle, monkeypatch
):
    manifest = synthetic_recursive_bundle
    out = manifest.parent / "attempt"
    original = td._compare_persisted_copy
    changed = []

    def alter(row, episodes, frames, raw, targets, opened, pins):
        assert targets[0].resolve().is_relative_to(manifest.parent) and not changed
        with targets[0].open("r+b") as dst:
            dst.seek(-1, 2)
            (byte,) = dst.read(1)
            dst.seek(-1, 2)
            dst.write(bytes([byte ^ 1]))
        changed.append(True)
        return original(row, episodes, frames, raw, targets, opened, pins)

    monkeypatch.setattr(td, "_compare_persisted_copy", alter)
    with pytest.raises(ValueError, match="changed original admitted pixels or times"):
        td.compact_bundle(manifest, out)
    assert changed == [True] and not out.exists()


@pytest.mark.parametrize("kind", ["tail-rgb", "tail-pts", "header", "sign", "crlf"])
def test_altered_bytes_before_new_identity(
    synthetic_recursive_bundle, monkeypatch, kind
):
    manifest = synthetic_recursive_bundle
    out = manifest.parent / "copy"
    touched = []
    if kind == "crlf":
        real = Path.write_text

        def windows_endings(p, text, *args, **kwargs):
            if p.name == "bundle.json":
                assert (
                    p != manifest
                    and p.resolve().is_relative_to(manifest.parent)
                    and "\n" in text
                )
                text = text.replace("\n", "\r\n")
                touched.append(True)
            return real(p, text, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", windows_endings)
    else:
        original = td._compare_persisted_copy

        def alter(row, episodes, frames, raw, targets, opened, pins):
            p = targets[0] if kind in ("tail-rgb", "header") else targets[1]
            assert p.resolve().is_relative_to(manifest.parent) and not touched
            if kind.startswith("tail-"):
                with p.open("ab") as dst:
                    dst.write(b"synthetic-extra-byte")
            elif kind == "header":
                size = len(opened[0][1])
                with p.open("r+b") as dst:
                    dst.seek(size - 2)
                    assert dst.read(1) == b" "
                    dst.seek(size - 2)
                    dst.write(b"\t")
            else:
                a = np.load(p, mmap_mode="r+", allow_pickle=False)
                assert a[0] == 0 and not np.signbit(a[0])
                a[0] = -0.0
                a.flush()
                assert a[0] == 0 and np.signbit(a[0])
                del a
            touched.append(True)
            return original(row, episodes, frames, raw, targets, opened, pins)

        monkeypatch.setattr(td, "_compare_persisted_copy", alter)
    with pytest.raises(
        ValueError, match="compact copy|changed original admitted pixels or times"
    ):
        td.compact_bundle(manifest, out)
    assert touched == [True] and not out.exists()


@pytest.mark.parametrize("edit", ["early-tail", "minus-to-plus", "one-crlf"])
def test_pre_pin_byte_changes(synthetic_recursive_bundle, tmp_path, monkeypatch, edit):
    manifest = synthetic_recursive_bundle.resolve()
    root = tmp_path.resolve()
    assert manifest == root / "bundle.json"
    out = root / "extra-copy"
    monkeypatch.setenv("TRUESKATE_COMPACT_UNIQUE_CHECKS", "1")
    seen = []

    def first_clock(path):
        return path.name == "pts.npy" and path.parent.name == "000000"

    if edit == "early-tail":
        # The writer still knows its declared end, even if the first stat sees a longer file.
        make = np.lib.format.open_memmap

        def append(filename, *args, **kwargs):
            a = make(filename, *args, **kwargs)
            p = Path(filename)
            if kwargs.get("mode") == "w+" and first_clock(p):
                assert p.resolve().is_relative_to(root) and not seen
                assert p.stat().st_size == a.offset + a.nbytes < 2048
                with p.open("ab") as f:
                    f.write(b"!")
                assert p.stat().st_size == a.offset + a.nbytes + 1
                seen.append(edit)
            return a

        monkeypatch.setattr(np.lib.format, "open_memmap", append)
        error = "compact copy"
    elif edit == "minus-to-plus":
        # Start with a valid negative zero and normalize only the first staged clock.
        src = root / "fixture-train" / "pts.npy"
        assert src.resolve().is_relative_to(root) and src.stat().st_size < 2048
        t = np.load(src, allow_pickle=False)
        assert t[0] == 0
        t[0] = -0.0
        np.save(src, t, allow_pickle=False)
        flush = np.memmap.flush

        def normalize(a, *args, **kwargs):
            p = Path(a.filename)
            if first_clock(p) and a.flags.writeable:
                assert p.resolve().is_relative_to(root) and not seen
                assert a[0] == 0 and np.signbit(a[0])
                a[0] = 0.0
                assert np.array_equal(a, t) and a.tobytes() != t.tobytes()
                seen.append(edit)
            return flush(a, *args, **kwargs)

        monkeypatch.setattr(np.memmap, "flush", normalize)
        error = "changed original admitted pixels or times"
    else:
        write = Path.write_text

        def rewrite(p, text, *args, **kwargs):
            result = write(p, text, *args, **kwargs)
            if p.name == "bundle.json" and p != manifest:
                assert p.resolve().is_relative_to(root) and not seen
                data = p.read_bytes()
                assert data == text.encode("utf-8") and b"\n" in data
                p.write_bytes(data.replace(b"\n", b"\r\n", 1))
                assert p.read_text() == text and p.read_bytes() != data
                seen.append(edit)
            return result

        monkeypatch.setattr(Path, "write_text", rewrite)
        error = "compact copy manifest changed"

    with pytest.raises(ValueError, match=error):
        td.compact_bundle(manifest, out)
    assert seen == [edit] and not out.exists()
