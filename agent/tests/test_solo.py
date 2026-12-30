"""Regression tests for the no-search policy. No release weights needed."""
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from antezero_agent import bot
from antezero_agent.env import ACTIONS
from antezero_agent.ours.solo import Solo, VERB


def fake_policy(a):
    model = Mock(d=4)
    logits = torch.zeros(1, len(ACTIONS))
    model.return_value = (logits, None, None, torch.zeros(1, 4))
    model.action_dist.return_value = (torch.log_softmax(logits, 1), None)

    def act(x, mask, *args, **kwargs):
        op = a if mask[0, a] else int(mask[0].nonzero()[0, 0])
        picks = torch.tensor([[2, -1] if op == a else [3, -1]])
        return torch.tensor([op]), torch.tensor([-1.]), torch.tensor([0.]), picks, None, None
    model.act.side_effect = act
    return model


def inputs(*actions):
    mask = torch.zeros(1, len(ACTIONS), dtype=torch.bool)
    mask[0, list(actions)] = True
    return torch.zeros(1, 11), mask, None, None, None


@pytest.mark.parametrize("gap,worth,change", [(0.49, 2, False), (0.5, 1, False), (0.5, 1.01, True)])
def test_advisor_thresholds_and_card_reselection(gap, worth, change):
    a, b, sell, move = map(ACTIONS.index, ("END_SHOP", "BUY_USE_0", "SELL_JOKER_0", "REORDER_JOKERS"))
    m = Solo.__new__(Solo)
    m.outer, m.advisor, m.inner = fake_policy(a), fake_policy(a), fake_policy(ACTIONS.index("PLAY"))
    scores = m.advisor.return_value[0]
    scores[0, b], scores[0, sell], scores[0, move] = gap, 50, 60
    m.w1 = np.zeros(17, np.float32)
    m.w2 = np.zeros(5 * VERB.shape[1] + 30 + 8, np.float32)
    m.w2[-9] = worth  # intercept
    assert m.choose(*inputs(a, b, sell, move))[:2] == ((b, [3]) if change else (a, [2]))
    assert m.outer.act.call_count == 1 + change
    m.advisor.reset_mock()
    assert m.choose(*inputs(a, sell, move))[:2] == (a, [2])
    assert m.choose(*inputs(ACTIONS.index("PLAY"), b))[0] == ACTIONS.index("PLAY")
    m.advisor.assert_not_called()


def test_calibrated_choice_is_final_only_without_search(monkeypatch):
    p = bot.Pilot.__new__(bot.Pilot)
    p.search, p.solo, p.richer, p.guard = "none", Solo.__new__(Solo), 1, "odds"
    p.env, p.decided, p.salt = None, 0, 0
    called = []
    monkeypatch.setattr(bot, "guard", lambda e, act, *args: (called.append("guard") or act, None))
    monkeypatch.setattr(bot, "richer", lambda e, act, *args: (called.append("richer") or act, None))
    assert p.overrule(0, [2]) == ((0, [2]), None)
    assert called == []
    p.search = "key"
    p.overrule(0, [2])
    assert called == ["guard", "richer"]
