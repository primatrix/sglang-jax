import pytest

from sgl_jax.srt.speculative.standalone_draft_state import (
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


def make_ssd_request():
    from sgl_jax.srt.speculative.standalone_draft_state import DraftNode, DraftRequest

    node = DraftNode(DraftStream([10], 4))
    for position, token in enumerate([11, 12, 13, 14], 1):
        node.stream.publish(0, position, token)
        node.predictions[position] = (token, token + 100)
    request = DraftRequest(node)
    request.plan([11, 12, 13])
    request.prepare_branches(4)
    return request


def test_fixed_fanout_includes_full_acceptance_bonus():
    request = make_ssd_request()
    assert set(request.branches) == {(0, 111), (1, 112), (2, 113), (3, 14)}
    assert request.prepare_branches(4) == 0
    assert request.branches[2, 113].stream.committed == [10, 11, 12, 113]
    assert request.branches[3, 14].stream.committed == [10, 11, 12, 13, 14]


@pytest.mark.parametrize("accepted", [0, 1, 2, 3])
def test_selected_branches_preserve_all_target_outcomes(accepted):
    request = make_ssd_request()
    request.branches.clear()
    request.branch_accept_lengths = (2, 3)
    assert request.prepare_branches(4) == 2
    assert set(request.branches) == {(2, 113), (3, 14)}
    old = request.active
    recovery = (111, 112, 113, 14)[accepted]
    key = (accepted, recovery)
    branch = request.branches.get(key)
    if branch is not None:
        branch.stream.publish(0, len(branch.stream.committed), 80)
    request.pending_outcome = key
    output = [11, 12, 13][:accepted] + [recovery]
    result = request.commit(output)
    assert request.active.stream.committed == [10, *output]
    if accepted in (2, 3):
        assert result == "branch_ready_hits"
        assert request.active is branch
        assert list(request.active.stream.candidates) == [80]
    else:
        assert result == "branch_misses"
        assert request.active.source is old
        assert not request.active.stream.candidates
    assert not request.branches


def test_selected_branches_respect_shortened_or_mismatching_windows():
    request = make_ssd_request()
    request.branch_accept_lengths = (2, 3)
    request.plan([11])
    assert request.prepare_branches(4) == 0
    request.plan([11, 99, 13])
    assert request.prepare_branches(4) == 0
    request.plan([11, 12])
    assert request.prepare_branches(4) == 1
    assert set(request.branches) == {(2, 13)}


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_target_outcome_promotes_matching_branch_and_preserves_partial_draft(count):
    request = make_ssd_request()
    key = next(key for key in request.branches if key[0] == count)
    branch = request.branches[key]
    branch.stream.publish(0, len(branch.stream.committed), 80)
    request.pending_outcome = key
    output = [11, 12, 13][:count] + [key[1]]
    assert request.commit(output) == "branch_ready_hits"
    assert request.active is branch
    assert list(branch.stream.candidates) == [80]
    assert not request.branches
    assert request.window is None


def test_pending_hit_retains_inflight_identity_but_miss_retires_old_node():
    request = make_ssd_request()
    branch = request.branches[1, 112]
    request.pending_outcome = (1, 112)
    assert request.commit([11, 112]) == "branch_pending_hits"
    assert request.active is branch
    assert branch.stream.publish(0, 3, 80)
    request.pending_outcome = (0, 90)
    assert request.commit([90]) == "branch_misses"
    assert request.active is not branch
    assert request.active.source is branch
    assert request.active.stream.committed == [10, 11, 112, 90]
    assert branch not in request.nodes()


def test_inflight_branch_promotion_retains_old_nodes_until_collect():
    request = make_ssd_request()
    old = request.active
    branch = request.branches[1, 112]
    request.pending_outcome = (1, 112)

    assert request.commit([11, 112], preserve_inflight=True) == "branch_pending_hits"
    assert request.active is branch
    assert not request.branches
    assert old in request.retained_nodes
    assert branch not in request.retained_nodes

    request.retained_nodes.clear()
    assert old not in request.retained_nodes


def test_changed_window_and_truncated_output_cannot_select_wrong_branch():
    request = make_ssd_request()
    old = request.branches[2, 113]
    request.plan([11])
    assert not request.branches
    request.prepare_branches(4)
    assert set(request.branches) == {(0, 111), (1, 12)}
    request.pending_outcome = (1, 12)
    assert request.commit([11]) == "continuation_hits"
    assert request.active is not old
    assert request.active.stream.committed == [10, 11]


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_verify_target_bonus_at_every_acceptance_length(count):
    predictions = [11, 12, 13, 90]
    predictions[count] = 90
    tokens, accepted = verify_greedy([11, 12, 13], predictions)
    assert accepted == count
    assert tokens == [11, 12, 13][:count] + [90]


def test_ngram_uses_only_confirmed_history():
    from sgl_jax.srt.speculative.standalone_draft_state import ngram_proposals

    assert ngram_proposals([1, 2, 3, 4, 7, 8, 1, 2, 3, 4], 3) == [7, 8, 1]
    assert ngram_proposals([9], 3) == []
    assert ngram_proposals([1, 2, 3], 3) == []


def test_inflight_suffix_rebase_requires_ancestor_and_matching_tokens():
    from collections import deque

    from sgl_jax.srt.speculative.standalone_draft_state import DraftNode, DraftRequest

    old = DraftNode(DraftStream([10], 4))
    request = DraftRequest(old)
    request.commit([11])  # Target advanced while old's model forward was pending.
    old.stream.candidates = deque([11, 12, 13, 14])
    old.predictions = {i: (10 + i, 110 + i) for i in range(1, 5)}
    assert request.rebase_inflight(old)
    assert list(request.active.stream.candidates) == [12, 13, 14]
    assert request.active.predictions == {i: old.predictions[i] for i in (2, 3, 4)}
    request.commit([99])
    assert not request.rebase_inflight(old)
    stranger = DraftNode(DraftStream([10, 11, 99], 4, deque([100])))
    assert not request.rebase_inflight(stranger)


def test_active_ready_for_branches_gates_on_window_completion():
    from sgl_jax.srt.speculative.standalone_draft_state import DraftNode, DraftRequest

    node = DraftNode(DraftStream([10], 4))
    request = DraftRequest(node)
    # No planned window: branch expansion is unconstrained.
    assert request.active_ready_for_branches()

    request.plan([11, 12, 13])
    # Window planned but the active path has produced nothing yet: defer.
    assert not request.active_ready_for_branches()

    node.stream.publish(0, 1, 11)
    node.stream.publish(0, 2, 12)
    # Still short of the three-token window: keep deferring.
    assert not request.active_ready_for_branches()

    node.stream.publish(0, 3, 13)
    # Active path now owns its full window: expansion may proceed.
    assert request.active_ready_for_branches()


def test_active_ready_for_branches_allows_failed_active_recovery():
    from sgl_jax.srt.speculative.standalone_draft_state import DraftNode, DraftRequest

    node = DraftNode(DraftStream([10], 4))
    request = DraftRequest(node)
    request.plan([11, 12, 13])
    assert not request.active_ready_for_branches()
    # A failed active path cannot be repaired itself; do not block branches,
    # which are the recovery route, behind it.
    node.failed = True
    assert request.active_ready_for_branches()
