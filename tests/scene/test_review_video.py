import json
import socket
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from trueskate_ai.model2.scene import review


def synthetic_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (32, 24))
    assert writer.isOpened()
    for index in range(12):
        writer.write(np.full((24, 32, 3), index * 15, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def review_server(tmp_path):
    video = synthetic_video(tmp_path / "synthetic.mp4")
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({
        "schema": "scene_labels_v1",
        "recordings": [{"id": "source-safe-id", "video": str(video)}],
        "episodes": [],
    }))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    returned = []
    thread = threading.Thread(
        target=lambda: returned.append(review.serve(raw, port=port)), daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            with urlopen(base + "/manifest", timeout=1) as response:
                assert response.status == 200
            break
        except (URLError, ConnectionError):
            time.sleep(0.02)
    else:
        pytest.fail("review server did not start")
    try:
        yield base, video
    finally:
        if thread.is_alive():
            body = json.dumps({"schema": "scene_review_v1", "episodes": []}).encode()
            try:
                with urlopen(Request(base + "/export", data=body), timeout=2):
                    pass
            except (URLError, HTTPError):
                pass
            thread.join(timeout=3)
        assert not thread.is_alive()


def test_parse_byte_ranges():
    assert review.parse_byte_range(None, 100) is None
    assert review.parse_byte_range("bytes=4-9", 100) == (4, 9)
    assert review.parse_byte_range("bytes=4-", 100) == (4, 99)
    assert review.parse_byte_range("bytes=-12", 100) == (88, 99)
    assert review.parse_byte_range("bytes=-200", 100) == (0, 99)
    assert review.parse_byte_range("bytes=90-200", 100) == (90, 99)
    assert review.parse_byte_range("bytes=0-1,4-5", 100) is None
    assert review.parse_byte_range("items=0-1", 100) is None
    for value, size in (("bytes=100-", 100), ("bytes=9-2", 100),
                        ("bytes=-0", 100), ("bytes=0-", 0)):
        with pytest.raises(ValueError):
            review.parse_byte_range(value, size)


def test_video_endpoint_streams_full_file_and_single_ranges(review_server):
    base, video = review_server
    original = video.read_bytes()

    with urlopen(base + "/video/0") as response:
        assert response.status == 200
        assert response.headers["Content-Type"].startswith("video/")
        assert response.headers["Accept-Ranges"] == "bytes"
        assert int(response.headers["Content-Length"]) == len(original)
        assert response.read() == original

    request = Request(base + "/video/0", headers={"Range": "bytes=2-17"})
    with urlopen(request) as response:
        assert response.status == 206
        assert response.headers["Content-Range"] == f"bytes 2-17/{len(original)}"
        assert response.headers["Content-Length"] == "16"
        assert response.read() == original[2:18]

    request = Request(base + "/video/0", headers={"Range": "bytes=9-"})
    with urlopen(request) as response:
        assert response.headers["Content-Range"] == f"bytes 9-{len(original)-1}/{len(original)}"
        assert response.read() == original[9:]

    request = Request(base + "/video/0", headers={"Range": "bytes=-11"})
    with urlopen(request) as response:
        assert response.headers["Content-Range"] == f"bytes {len(original)-11}-{len(original)-1}/{len(original)}"
        assert response.read() == original[-11:]

    request = Request(base + "/video/0", headers={"Range": "bytes=0-1,4-5"})
    with urlopen(request) as response:
        assert response.status == 200
        assert "Content-Range" not in response.headers
        assert response.read() == original

    request = Request(base + "/video/0", method="HEAD", headers={"Range": "bytes=2-5"})
    with urlopen(request) as response:
        assert response.status == 206
        assert response.headers["Content-Range"] == f"bytes 2-5/{len(original)}"
        assert response.headers["Content-Length"] == "4"
        assert response.read() == b""


def test_video_endpoint_reports_unsatisfiable_ranges(review_server):
    base, video = review_server
    size = video.stat().st_size
    for value in (f"bytes={size}-", "bytes=-0", "bytes=8-3"):
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/video/0", headers={"Range": value}))
        assert error.value.code == 416
        assert error.value.headers["Accept-Ranges"] == "bytes"
        assert error.value.headers["Content-Range"] == f"bytes */{size}"
        assert error.value.headers["Content-Length"] == "0"


def test_video_and_frame_routes_only_accept_mapped_nonnegative_indices(review_server):
    base, _ = review_server
    for path in ("/video/-1", "/video/1", "/video/not-a-number",
                 "/video/%2Fetc%2Fpasswd", "/frame/-1/0", "/frame/1/0",
                 "/video/" + "9" * 5000):
        with pytest.raises(HTTPError) as error:
            urlopen(base + path)
        assert error.value.code == 404


def test_native_frames_decode_one_exact_frame_and_keep_a_bounded_lru(monkeypatch, tmp_path):
    times = np.arange(700, dtype=float) / 30
    source = {"source-id": {"video": str(tmp_path / "synthetic.mp4"), "times": times}}
    requested = []

    def decode(video, pts, index):
        start=end=pts[index]
        requested.append((start, end, index))
        return np.full((8, 8, 3), index % 256, dtype=np.uint8)

    monkeypatch.setattr(review, "decode_native_frame", decode)
    cache = review.NativeFrames(source, max_count=2, max_bytes=1024 * 1024)
    first = cache.frame("source-id", 510)
    assert cache.frame("source-id", 510) == first
    cache.frame("source-id", 511)
    cache.frame("source-id", 510)
    cache.frame("source-id", 512)

    assert requested == [(times[index], times[index], index) for index in (510, 511, 512)]
    assert list(cache.frames) == [("source-id", 510), ("source-id", 512)]
    assert len(cache.frames) <= 2
    assert cache.cache_bytes == sum(map(len, cache.frames.values()))
    assert cache.cache_bytes <= cache.max_bytes
    cache.close()
    assert cache.cache_bytes == 0 and not cache.frames


def test_native_frame_cache_does_not_exceed_byte_budget(monkeypatch, tmp_path):
    times = np.arange(4, dtype=float) / 30
    source = {"source-id": {"video": str(tmp_path / "synthetic.mp4"), "times": times}}
    calls = []

    def decode(video, pts, index):
        start=end=pts[index]
        calls.append(index)
        return np.full((16, 16, 3), index, dtype=np.uint8)

    monkeypatch.setattr(review, "decode_native_frame", decode)
    cache = review.NativeFrames(source, max_count=8, max_bytes=1)
    cache.frame("source-id", 2)
    cache.frame("source-id", 2)
    assert calls == [2, 2]
    assert cache.cache_bytes == 0
    assert not cache.frames


def test_fast_native_frame_seek_matches_canonical_pixels(tmp_path):
    path=synthetic_video(tmp_path/'native.mp4')
    times=review.video_times(path)
    for index in (0,3,len(times)-1):
        actual=review.decode_native_frame(path,times,index)
        frames,_,numbers=review._decode_source_frames(path,times,start=times[index],end=times[index])
        assert numbers==[index]
        np.testing.assert_array_equal(actual,frames[0])


def test_native_seek_without_a_matching_frame_uses_canonical_fallback(monkeypatch,tmp_path):
    from types import SimpleNamespace
    times=np.arange(5)/60
    expected=np.full((4,4,3),27,np.uint8)
    calls=[]
    monkeypatch.setattr(review.subprocess,'run',lambda *a,**k:SimpleNamespace(stdout=b''))
    def canonical(path,pts,*,start,end):
        calls.append((start,end))
        return [expected],[float(times[2])],[2]
    monkeypatch.setattr(review,'_decode_source_frames',canonical)
    np.testing.assert_array_equal(review.decode_native_frame(tmp_path/'fixture.mp4',times,2),expected)
    assert calls==[(times[2],times[2])]
