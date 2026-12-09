import pytest

from sgl_jax.srt.speculative.external_stream_state import (
    DraftStream,
    first_released_slot,
    verify_greedy,
)


def test_full_match_preserves_unverified_suffix_and_inflight_proposal():
    stream = DraftStream([10], 4)
    for position, token in enumerate([11, 12, 13], start=1):
        assert stream.publish(0, position, token)

    output, accepted = verify_greedy([11, 12], [11, 12])
    assert accepted == 2
    stream.commit(output)
    assert stream.committed == [10, 11, 12]
    assert list(stream.candidates) == [13]
    assert stream.publish(0, 4, 14)


@pytest.mark.parametrize(("prediction", "accepted"), [([90, 12], 0), ([11, 90], 1)])
def test_rejection_drops_suffix_and_fences_late_predictions(prediction, accepted):
    stream = DraftStream([10], 4)
    for position, token in enumerate([11, 12, 13], start=1):
        assert stream.publish(0, position, token)

    output, count = verify_greedy([11, 12], prediction)
    assert count == accepted
    assert output == prediction[: accepted + 1]
    stream.commit(output)
    assert stream.committed == [10, *output]
    assert stream.ahead == 0
    assert not stream.publish(0, 4, 14)
    assert stream.publish(1, len(stream.committed), 91)


def test_target_only_progress_after_starvation():
    stream = DraftStream([10], 2)
    stream.commit([11, 12])
    assert not stream.publish(0, 1, 11)
    assert not stream.publish(1, 4, 14)
    assert stream.publish(1, 3, 13)
    assert stream.publish(1, 4, 14)
    with pytest.raises(RuntimeError):
        stream.publish(1, 5, 15)


@pytest.mark.parametrize(
    ("keep", "page_size", "expected"), [(0, 4, 0), (3, 4, 4), (4, 4, 4), (5, 1, 5)]
)
def test_reclaim_only_whole_pages_beyond_the_live_prefix(keep, page_size, expected):
    assert first_released_slot(keep, page_size) == expected
