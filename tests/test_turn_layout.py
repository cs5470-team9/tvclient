"""Unit tests for turn layouts (pure; no server or sandbox).

Run from the client checkout: python -m unittest discover -s tests -v
"""

import json
import random
import unittest

from tvclient.tool_call import ToolCall
from tvclient.turn_layout import (
    MAX_KEY_BYTES,
    HybridLayout,
    PerCallLayout,
    WholeTurnLayout,
    entry_key,
    make_layout,
)


class Call(ToolCall):
    def __init__(self, name: str, mutates: bool = True):
        self.name = name
        self.mutates = mutates

    def to_dict(self) -> dict:
        return {"call": self.name}

    def will_mutate_state(self) -> bool:
        return self.mutates


def W(name):
    return Call(name, True)


def R(name):
    return Call(name, False)


ALL_LAYOUTS = [
    PerCallLayout(),
    WholeTurnLayout("sorted"),
    WholeTurnLayout("emitted"),
    HybridLayout("sorted"),
    HybridLayout("emitted"),
]


def keys(plan):
    return [entry.key for entry in plan.entries]


def chain_keys(plan):
    return [step.key for step in plan.chain]


def results_for(plan):
    """Simulated execution: each call's result names the call."""
    return plan.results([[f"out:{c.name}" for c in entry.calls] for entry in plan.entries])


class OneCallTurns(unittest.TestCase):
    def test_one_write_is_identical_to_the_legacy_key_in_every_layout(self):
        call = W("a")
        for layout in ALL_LAYOUTS:
            plan = layout.plan([call])
            self.assertEqual(keys(plan), [call.serialize()], layout.name)
            self.assertEqual(chain_keys(plan), [call.serialize()], layout.name)
            self.assertEqual(plan.chain[0].replay_calls, (call,))
            self.assertEqual(plan.entries[0].encode(["x"]), "x")
            self.assertEqual(plan.entries[0].decode("x"), ["x"])

    def test_one_read_never_extends_the_chain(self):
        call = R("a")
        for layout in ALL_LAYOUTS:
            plan = layout.plan([call])
            self.assertEqual(keys(plan), [call.serialize()], layout.name)
            self.assertEqual(plan.chain, (), layout.name)
            self.assertFalse(plan.entries[0].mutates)

    def test_empty_turn(self):
        for layout in ALL_LAYOUTS:
            plan = layout.plan([])
            self.assertEqual((plan.entries, plan.call_map, plan.chain), ((), (), ()))


class PerCall(unittest.TestCase):
    def test_turns_sharing_a_call_share_its_entry(self):  # T16, per-call
        a, b, c = W("a"), W("b"), W("c")
        plan_ab, plan_ac = PerCallLayout().plan([a, b]), PerCallLayout().plan([a, c])
        self.assertIn(a.serialize(), keys(plan_ab))
        self.assertIn(a.serialize(), keys(plan_ac))

    def test_chain_is_the_sorted_distinct_writes(self):
        calls = [W("c"), R("r"), W("a"), W("b")]
        plan = PerCallLayout().plan(calls)
        expected = sorted(c.serialize() for c in calls if c.mutates)
        self.assertEqual(chain_keys(plan), expected)
        self.assertEqual(chain_keys(plan), chain_keys(PerCallLayout().plan(list(reversed(calls)))))
        for step in plan.chain:
            self.assertEqual(len(step.replay_calls), 1)
            self.assertEqual(step.replay_calls[0].serialize(), step.key)
        # The first chain node is also that write's lookup entry.
        self.assertIn(plan.chain[0].key, keys(plan))

    def test_duplicates_are_merged(self):  # T17, per-call
        a = W("a")
        plan = PerCallLayout().plan([a, R("r"), W("a")])
        self.assertEqual(keys(plan), [a.serialize(), R("r").serialize()])
        self.assertEqual(chain_keys(plan), [a.serialize()])
        self.assertEqual(plan.call_map, ((0, 0), (1, 0), (0, 0)))
        self.assertEqual(results_for(plan), ["out:a", "out:r", "out:a"])


class WholeTurn(unittest.TestCase):
    def test_different_turns_are_different_entries(self):  # T16
        a, b, c = W("a"), W("b"), W("c")
        plan_ab = WholeTurnLayout().plan([a, b])
        plan_ac = WholeTurnLayout().plan([a, c])
        self.assertEqual(len(plan_ab.entries), 1)
        self.assertNotEqual(keys(plan_ab), keys(plan_ac))
        self.assertNotIn(a.serialize(), keys(plan_ab))

    def test_group_key_is_a_json_list_and_never_a_call_key(self):
        plan = WholeTurnLayout().plan([W("b"), R("a")])
        key = plan.entries[0].key
        self.assertEqual(json.loads(key), [R("a").serialize(), W("b").serialize()])
        self.assertTrue(key.startswith("["))
        self.assertTrue(W("b").serialize().startswith("{"))

    def test_sorted_ignores_emission_order_and_emitted_does_not(self):
        a, b = W("a"), R("b")
        self.assertEqual(keys(WholeTurnLayout("sorted").plan([a, b])),
                         keys(WholeTurnLayout("sorted").plan([b, a])))
        self.assertNotEqual(keys(WholeTurnLayout("emitted").plan([a, b])),
                            keys(WholeTurnLayout("emitted").plan([b, a])))

    def test_chain_is_the_group_and_replays_only_writes(self):
        plan = WholeTurnLayout().plan([R("r"), W("b"), W("a")])
        self.assertEqual(chain_keys(plan), keys(plan))
        self.assertEqual([c.name for c in plan.chain[0].replay_calls], ["a", "b"])

    def test_reads_only_turn_does_not_extend_the_chain(self):
        plan = WholeTurnLayout().plan([R("a"), R("b")])
        self.assertEqual(len(plan.entries), 1)
        self.assertFalse(plan.entries[0].mutates)
        self.assertEqual(plan.chain, ())

    def test_duplicates_are_kept(self):  # T17, whole-turn
        plan = WholeTurnLayout().plan([W("a"), W("a")])
        self.assertEqual(len(plan.entries[0].calls), 2)
        self.assertEqual(len(plan.chain[0].replay_calls), 2)
        self.assertEqual(plan.call_map, ((0, 0), (0, 1)))


class Hybrid(unittest.TestCase):
    def test_reads_are_separate_and_writes_are_one_group(self):
        calls = [R("r1"), W("b"), R("r2"), W("a")]
        plan = HybridLayout().plan(calls)
        group = plan.entries[0]
        self.assertTrue(group.mutates)
        self.assertEqual([c.name for c in group.calls], ["a", "b"])
        self.assertEqual(keys(plan)[1:], [R("r1").serialize(), R("r2").serialize()])
        self.assertEqual(chain_keys(plan), [group.key])

    def test_single_write_is_its_own_key(self):
        plan = HybridLayout().plan([R("r"), W("a")])
        self.assertEqual(keys(plan), [W("a").serialize(), R("r").serialize()])
        self.assertEqual(chain_keys(plan), [W("a").serialize()])

    def test_shares_reads_but_not_write_groups(self):  # T16, hybrid
        plan_1 = HybridLayout().plan([R("r"), W("a"), W("b")])
        plan_2 = HybridLayout().plan([R("r"), W("a"), W("c")])
        self.assertIn(R("r").serialize(), keys(plan_2))
        self.assertNotEqual(plan_1.entries[0].key, plan_2.entries[0].key)

    def test_duplicates_merge_reads_and_keep_writes(self):  # T17, hybrid
        plan = HybridLayout().plan([R("r"), W("w"), R("r"), W("w")])
        self.assertEqual(len(plan.entries), 2)
        self.assertEqual(len(plan.entries[0].calls), 2)
        self.assertEqual(results_for(plan), ["out:r", "out:w", "out:r", "out:w"])
        self.assertEqual(plan.call_map[1], (0, 0))
        self.assertEqual(plan.call_map[3], (0, 1))


class Mapping(unittest.TestCase):
    def test_results_follow_input_order_for_shuffled_turns(self):  # T12 at unit level
        rng = random.Random(5470)
        pool = [W("a"), W("b"), W("c"), R("x"), R("y")]
        for _ in range(300):
            calls = [rng.choice(pool) for _ in range(rng.randint(1, 6))]
            for layout in ALL_LAYOUTS:
                plan = layout.plan(calls)
                self.assertEqual(results_for(plan), [f"out:{c.name}" for c in calls], layout.name)
                self.assertEqual(len(set(keys(plan))), len(plan.entries), "entries must be distinct")
                # Every call is covered, and every entry slot is used.
                used = {slot for slot in plan.call_map}
                for index, entry in enumerate(plan.entries):
                    for position in range(len(entry.calls)):
                        self.assertIn((index, position), used)

    def test_plans_are_deterministic(self):
        calls = [W("b"), R("x"), W("a"), R("x")]
        for layout in ALL_LAYOUTS:
            self.assertEqual(layout.plan(calls), layout.plan(list(calls)))

    def test_chain_replays_match_layout_semantics(self):
        calls = [W("a"), W("a"), W("b"), R("r")]
        writes = lambda plan: sorted(c.name for step in plan.chain for c in step.replay_calls)
        self.assertEqual(writes(PerCallLayout().plan(calls)), ["a", "b"])
        self.assertEqual(writes(WholeTurnLayout().plan(calls)), ["a", "a", "b"])
        self.assertEqual(writes(HybridLayout().plan(calls)), ["a", "a", "b"])


class Encoding(unittest.TestCase):
    def test_group_values_round_trip(self):
        entry = WholeTurnLayout().plan([W("a"), R("b")]).entries[0]
        value = entry.encode(["", "line\nwith \"quotes\""])
        self.assertEqual(entry.decode(value), ["", "line\nwith \"quotes\""])

    def test_malformed_group_values_are_rejected(self):
        entry = WholeTurnLayout().plan([W("a"), R("b")]).entries[0]
        for bad in ["not json", "{}", "[\"only one\"]", "[1, 2]"]:
            with self.assertRaises(ValueError):
                entry.decode(bad)
        with self.assertRaises(ValueError):
            entry.encode(["one"])

    def test_oversize_keys_are_hashed(self):
        big = [W("x" * 40_000), W("y" * 40_000)]
        key = entry_key(big)
        self.assertTrue(key.startswith("sha256:"))
        self.assertEqual(key, entry_key(list(big)))
        self.assertLessEqual(len(entry_key([W("z" * (MAX_KEY_BYTES + 1))]).encode()), MAX_KEY_BYTES)
        self.assertEqual(entry_key([W("small")]), W("small").serialize())

    def test_make_layout(self):
        self.assertIsInstance(make_layout("per_call"), PerCallLayout)
        self.assertEqual(make_layout("whole_turn", "emitted").order, "emitted")
        self.assertIsInstance(make_layout("hybrid"), HybridLayout)
        with self.assertRaises(ValueError):
            make_layout("nope")
        with self.assertRaises(ValueError):
            make_layout("hybrid", "random")


if __name__ == "__main__":
    unittest.main()
