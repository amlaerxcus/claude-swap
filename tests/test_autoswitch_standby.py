"""Standby accounts and the manual hold (autoswitch.py).

A standby account is a reserve: every ranking puts it after the regular
accounts, an escape takes a regular account under its lines before it, the
opportunistic moves never land on it, and while it is active the `handback`
trigger leaves it once a regular account has room again. A switch made by hand
holds against every opportunistic move until the account reaches its line.

Synthetic fixtures only, on the harness's temporary home and file backend.
"""

from __future__ import annotations

import pytest

from claude_swap.autoswitch import NoSwitchEvent, SwitchEvent, TickOutcome
from tests.test_autoswitch import EngineHarness, _iso_at, _usage7

DAY = 86400.0


def _fleet(temp_home, *, standby=("4",), **settings) -> EngineHarness:
    """Four accounts, account 1 live, ``standby`` marked as standby."""
    h = EngineHarness(temp_home, **settings)
    for num in range(1, 5):
        h.seed(num, f"account-{num}@example.test")
    h.make_live("account-1@example.test", 1)
    for num in standby:
        h.switcher.set_account_standby(num, True)
    return h


def _usage(h, pcts: dict[str, float], resets_in_days: dict[str, float]) -> dict:
    """5h utilization per account, 7d at 10% resetting in the given days."""
    return {
        num: _usage7(pct, 10.0, _iso_at(h.clock.now + resets_in_days[num] * DAY))
        for num, pct in pcts.items()
    }


# Account 4, the standby, resets soonest: weekly-first and consume-first would
# pick it first if it were a regular account.
RESETS = {"1": 5.0, "2": 4.0, "3": 6.0, "4": 1.0}


def _switches(h) -> list[SwitchEvent]:
    return [e for e in h.events if isinstance(e, SwitchEvent)]


def _reasons(h) -> list[str]:
    return [e.reason for e in h.events if isinstance(e, NoSwitchEvent)]


def _engine_lands_on(h, num: str) -> None:
    """Let the engine itself switch to ``num`` (so `lastSwitchTo` names it):
    the active account over its line, every other one but ``num`` too."""
    pcts = {n: 95.0 for n in ("1", "2", "3", "4")}
    pcts[num] = 0.0
    assert h.tick_with_usage(_usage(h, pcts, RESETS)) is TickOutcome.SWITCHED
    assert str(h.active_number()) == num
    h.events.clear()


class TestLandingPrefersRegularAccounts:
    @pytest.mark.parametrize("strategy", ["weekly-first", "best", "consume-first"])
    def test_a_regular_account_under_its_lines_beats_a_sooner_resetting_standby(
        self, temp_home, strategy
    ):
        h = _fleet(temp_home, strategy=strategy)
        usage = _usage(h, {"1": 95, "2": 40, "3": 60, "4": 0}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert h.active_number() == 2

    @pytest.mark.parametrize("strategy", ["weekly-first", "best"])
    def test_the_standby_is_taken_when_every_regular_account_is_over_its_lines(
        self, temp_home, strategy
    ):
        h = _fleet(temp_home, strategy=strategy)
        usage = _usage(h, {"1": 95, "2": 92, "3": 91, "4": 30}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert h.active_number() == 4

    @pytest.mark.parametrize("strategy", ["weekly-first", "best", "consume-first"])
    def test_an_escape_takes_the_standby_before_a_regular_account_over_its_lines(
        self, temp_home, strategy
    ):
        h = _fleet(temp_home, strategy=strategy)
        usage = _usage(h, {"1": 100, "2": 100, "3": 93, "4": 50}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert h.active_number() == 4
        assert _switches(h)[-1].trigger == "at-limit"

    def test_an_escape_takes_a_regular_account_under_its_lines_first(self, temp_home):
        h = _fleet(temp_home, strategy="weekly-first")
        usage = _usage(h, {"1": 100, "2": 70, "3": 100, "4": 0}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert h.active_number() == 2

    def test_with_every_account_over_its_lines_a_regular_one_goes_first(
        self, temp_home
    ):
        """All-above keeps its most-room ranking and margin, regular first."""
        h = _fleet(temp_home, strategy="weekly-first")
        usage = _usage(h, {"1": 99, "2": 95, "3": 98, "4": 91}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert h.active_number() == 2

    def test_consume_first_never_moves_onto_a_standby_below_the_line(self, temp_home):
        h = _fleet(temp_home, strategy="consume-first")
        usage = _usage(h, {"1": 20, "2": 20, "3": 20, "4": 0}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        # Account 2 resets sooner than 1; account 4 sooner still, but it is a
        # standby, and 1 is healthy.
        assert h.active_number() == 2


class TestHandback:
    def test_it_leaves_the_standby_once_a_regular_account_has_room_after_the_cooldown(
        self, temp_home
    ):
        h = _fleet(temp_home, strategy="weekly-first")
        _engine_lands_on(h, "4")
        usage = _usage(h, {"1": 95, "2": 0, "3": 95, "4": 30}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "cooldown"
        assert h.active_number() == 4

        h.clock.advance(h.settings.cooldown_seconds)
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 2
        assert _switches(h)[-1].trigger == "handback"

    def test_a_regular_account_short_of_the_margin_is_not_a_handback_target(
        self, temp_home
    ):
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "4")
        # 85% under a 90 line: 5 points of room, the margin is 10.
        usage = _usage(h, {"1": 95, "2": 85, "3": 95, "4": 30}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "on-standby"
        assert h.active_number() == 4

    @pytest.mark.parametrize("strategy", ["best", "consume-first"])
    def test_every_strategy_hands_back(self, temp_home, strategy):
        h = _fleet(temp_home, strategy=strategy, cooldown_seconds=0)
        _engine_lands_on(h, "4")
        usage = _usage(h, {"1": 95, "2": 10, "3": 95, "4": 30}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert h.active_number() == 2
        assert _switches(h)[-1].trigger == "handback"

    def test_the_landing_does_not_flap_back_to_the_standby(self, temp_home):
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "4")
        usage = _usage(h, {"1": 95, "2": 10, "3": 95, "4": 30}, RESETS)
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 2

        for _ in range(5):
            h.clock.advance(60)
            assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert h.active_number() == 2


class TestPriorityStrategy:
    def test_a_standby_ranks_below_every_tier(self, temp_home):
        h = _fleet(temp_home, strategy="priority-consume-first", cooldown_seconds=0)
        h.switcher.set_account_priority("4", 1000)
        usage = _usage(h, {"1": 95, "2": 40, "3": 60, "4": 0}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert h.active_number() == 2

    def test_its_return_to_a_higher_tier_hands_back(self, temp_home):
        h = _fleet(temp_home, strategy="priority-consume-first", cooldown_seconds=0)
        usage = _usage(h, {"1": 95, "2": 95, "3": 95, "4": 0}, RESETS)
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 4

        usage["3"]["five_hour"]["pct"] = 0.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 3
        assert _switches(h)[-1].trigger == "priority"


class TestManualHold:
    def test_a_hand_switch_onto_the_standby_holds_until_its_line(self, temp_home):
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "2")
        h.switcher.switch_to("4", json_output=True)       # by hand
        usage = _usage(h, {"1": 10, "2": 10, "3": 10, "4": 50}, RESETS)

        for _ in range(3):
            h.clock.advance(600)
            assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
            assert _reasons(h)[-1] == "manual-hold"
        assert h.active_number() == 4

        usage["4"]["five_hour"]["pct"] = 90.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 2      # weekly-first among the regular ones
        assert _switches(h)[-1].trigger == "proactive"

    def test_the_hold_ends_for_good_at_the_line(self, temp_home):
        """Held account at its line with nowhere to go: once its window rolls
        over, the handback the hold suppressed happens."""
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "2")
        h.switcher.switch_to("4", json_output=True)       # by hand
        usage = _usage(h, {"1": 100, "2": 100, "3": 100, "4": 92}, RESETS)
        assert h.tick_with_usage(usage) is TickOutcome.BLOCKED
        assert "manualHoldOn" not in h.state()

        usage["4"]["five_hour"]["pct"] = 5.0
        usage["3"]["five_hour"]["pct"] = 0.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 3
        assert _switches(h)[-1].trigger == "handback"
        assert h.state()["lastSeenActive"] == "3"

    def test_consume_first_does_not_move_off_a_hand_choice_below_its_line(
        self, temp_home
    ):
        h = _fleet(temp_home, standby=(), strategy="consume-first", cooldown_seconds=0)
        _engine_lands_on(h, "2")
        h.switcher.switch_to("3", json_output=True)       # by hand; resets last
        usage = _usage(h, {"1": 10, "2": 10, "3": 10, "4": 10}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "manual-hold"
        assert h.active_number() == 3

        usage["3"]["five_hour"]["pct"] = 90.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 4      # soonest reset, now that 3 is at its line

        # The engine's own landing is not held: consume-first resumes.
        h.switcher.switch_to("1", json_output=True)       # by hand again
        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "manual-hold"

    def test_priority_does_not_move_back_up_off_a_hand_choice(self, temp_home):
        h = _fleet(
            temp_home, standby=(), strategy="priority-consume-first",
            cooldown_seconds=0,
        )
        h.switcher.set_account_priority("2", 100)
        _engine_lands_on(h, "2")
        h.switcher.switch_to("3", json_output=True)       # by hand; tier 0
        usage = _usage(h, {"1": 10, "2": 10, "3": 10, "4": 10}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "manual-hold"

        usage["3"]["five_hour"]["pct"] = 90.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert h.active_number() == 2

    def test_a_forced_move_is_never_held(self, temp_home):
        h = _fleet(temp_home, strategy="weekly-first")
        _engine_lands_on(h, "2")
        h.switcher.switch_to("4", json_output=True)       # by hand
        usage = _usage(h, {"1": 30, "2": 10, "3": 30, "4": 100}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert _switches(h)[-1].trigger == "at-limit"
        assert h.active_number() == 2

    def test_a_hand_switch_back_to_the_engines_last_landing_holds(self, temp_home):
        """The engine landed on standby 4, the person moved to 2 and then back
        to 4 by hand: 4 is the engine's last landing, and still a hand choice."""
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "4")
        usage = _usage(h, {"1": 10, "2": 10, "3": 10, "4": 50}, RESETS)
        h.switcher.switch_to("2", json_output=True)       # by hand
        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        h.switcher.switch_to("4", json_output=True)       # by hand, back

        for _ in range(3):
            h.clock.advance(600)
            assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
            assert _reasons(h)[-1] == "manual-hold"
        assert h.active_number() == 4

        usage["4"]["five_hour"]["pct"] = 90.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert _switches(h)[-1].trigger == "proactive"
        assert h.active_number() == 2

    def test_a_hand_switch_while_no_engine_ran_holds(self, temp_home):
        """A switch between two separate `--once` runs is still a change the
        engine did not make."""
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "2")
        usage = _usage(h, {"1": 10, "2": 10, "3": 10, "4": 50}, RESETS)
        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        h.switcher.switch_to("4", json_output=True)       # by hand
        h.engine = h._make_engine()                        # the next process

        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "manual-hold"

    def test_the_engines_own_switch_is_never_held(self, temp_home):
        """Its landing on the standby, seen by the same and by a fresh engine."""
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "4")
        usage = _usage(h, {"1": 95, "2": 95, "3": 95, "4": 50}, RESETS)
        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "on-standby"
        h.engine = h._make_engine()

        usage["2"]["five_hour"]["pct"] = 0.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert _switches(h)[-1].trigger == "handback"

    def test_nothing_is_held_on_the_first_tick_without_history(self, temp_home):
        """No record of an earlier active account or of an engine landing:
        the account active at the first look counts as auto's own."""
        h = _fleet(temp_home, strategy="weekly-first")
        h.make_live("account-4@example.test", 4)
        usage = _usage(h, {"1": 10, "2": 10, "3": 10, "4": 50}, RESETS)

        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED

        assert _switches(h)[-1].trigger == "handback"

    def test_after_the_first_tick_a_hand_switch_holds(self, temp_home):
        h = _fleet(temp_home, strategy="weekly-first")
        usage = _usage(h, {"1": 10, "2": 10, "3": 10, "4": 50}, RESETS)
        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        h.switcher.switch_to("4", json_output=True)       # by hand

        assert h.tick_with_usage(usage) is TickOutcome.NO_ACTION
        assert _reasons(h)[-1] == "manual-hold"

    def test_dry_run_keeps_the_end_of_the_hold_in_memory(self, temp_home):
        h = _fleet(temp_home, strategy="weekly-first", cooldown_seconds=0)
        _engine_lands_on(h, "2")
        h.switcher.switch_to("4", json_output=True)       # by hand
        h.engine = h._make_engine(dry_run=True)
        state_before = h.state()
        usage = _usage(h, {"1": 100, "2": 100, "3": 100, "4": 92}, RESETS)
        assert h.tick_with_usage(usage) is TickOutcome.BLOCKED

        usage["4"]["five_hour"]["pct"] = 5.0
        usage["3"]["five_hour"]["pct"] = 0.0
        assert h.tick_with_usage(usage) is TickOutcome.SWITCHED
        assert _switches(h)[-1].dry_run
        assert h.state() == state_before
