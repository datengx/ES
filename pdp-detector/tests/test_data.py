import numpy as np
import pytest

from pdp.data.manifest import (
    assert_no_leakage, build_manifest, connected_components, group_key,
)
from pdp.schema import Capstone, LabelRecord, read_jsonl, write_jsonl


def rec(image, code, sess, version=3):
    caps = [Capstone(r, [1.0, 2.0], [[0.0, 0.0]] * 4, 0.01)
            for r in ("TL", "TR", "BL")]
    return LabelRecord(image, 120, 120, True, "sha1", version, "M",
                       17 + 4 * version, 3.0,
                       [[1, 0, 0], [0, 1, 0], [0, 0, 1]], caps,
                       session=sess, code_id=code)


def corpus(n_sessions=6, n_codes=4, n_frames=20):
    return [rec(f"s{s}/c{c}/f{f}.png", f"code{s}_{c}", f"sess{s}")
            for s in range(n_sessions) for c in range(n_codes)
            for f in range(n_frames)]


def test_jsonl_roundtrip(tmp_path):
    recs = corpus(2, 2, 2)
    p = tmp_path / "labels.jsonl"
    assert write_jsonl(p, recs) == len(recs)
    back = list(read_jsonl(p))
    assert len(back) == len(recs)
    assert back[0].image == recs[0].image
    assert [c.role for c in back[0].capstones] == ["TL", "TR", "BL"]


def test_schema_validation_rejects_bad_records():
    r = rec("a.png", "c", "s")
    r.capstones = r.capstones[:2]
    with pytest.raises(ValueError):
        r.validate()

    r2 = rec("a.png", "c", "s")
    r2.grid_size = 999
    with pytest.raises(ValueError):
        r2.validate()

    r3 = rec("a.png", "c", "s")
    r3.capstones[0].role = "XX"
    with pytest.raises(ValueError):
        r3.validate()


def test_split_is_by_component_not_by_frame():
    recs = corpus()
    man = build_manifest(recs, 0.2, 0.2, seed=1)
    assert_no_leakage(recs, man)
    assert sum(man.counts.values()) == len(recs)
    # No frame appears twice.
    all_idx = [i for v in man.splits.values() for i in v]
    assert len(all_idx) == len(set(all_idx))


def test_shared_code_merges_sessions_into_one_component():
    recs = corpus(6, 4, 5)
    assert len(connected_components(recs)) == 6
    # The same physical code shot in a second session must join them.
    recs2 = recs + [rec("x/f.png", "code0_0", "sess5")]
    assert len(connected_components(recs2)) == 5


def test_leakage_detector_fires():
    recs = corpus()
    man = build_manifest(recs, 0.2, 0.2, seed=1)
    man.splits["val"].append(man.splits["train"][0])
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_leakage(recs, man)


def test_unsplittable_corpus_raises_rather_than_leaking():
    recs = [rec(f"f{i}.png", "one_code", "one_session") for i in range(50)]
    with pytest.raises(ValueError, match="component"):
        build_manifest(recs)


def test_group_key_falls_back_to_payload():
    r = rec("a.png", "", "")
    r.code_id = ""
    assert group_key(r) == ("sha1", "unknown_session")
