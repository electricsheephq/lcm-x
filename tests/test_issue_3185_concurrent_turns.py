"""An overlapping request and a lost end can give the same three callbacks (#3185)."""

import pytest

from tests.test_prep_yields_to_turns import _isolated as _isolated, hooks as hooks, provider as provider


class UnprotectedTurn(AssertionError):
    """The first turn is still running when the second one completes."""


@pytest.mark.parametrize("first,second", [("one", "two"), ("", "")], ids=["distinct", "empty"])
@pytest.mark.xfail(strict=True, raises=UnprotectedTurn, reason="#3185: a second turn replaces a live mark")
def test_preparation_waits_for_both_turns_on_one_session(hooks, first, second):
    ctx, _, prep = hooks
    pre = ctx.hooks["pre_llm_call"][0]
    post = ctx.hooks["post_llm_call"][0]
    pre(session_id="S", turn_id=first)
    pre(session_id="S", turn_id=second)
    assert prep._LEAF_PREP._foreground_active()
    post(session_id="S", turn_id=second)
    protected = prep._LEAF_PREP._foreground_active()
    post(session_id="S", turn_id=first)
    assert not prep._LEAF_PREP._foreground_active()
    if not protected:
        raise UnprotectedTurn("another chat can start a summary during the first turn")
