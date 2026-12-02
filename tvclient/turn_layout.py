"""Turn layouts: how one turn of concurrent tool calls maps onto cache entries.

A turn is the list of tool calls a model emits together; they run concurrently,
so their relative order is undefined. A layout decides two things:

  entries  what is claimed under the pre-turn prefix (one call's result, or a
           group of calls whose value is the JSON list of their results)
  chain    how the post-turn state extends the stateful prefix that every later
           turn is keyed under, and what must be re-run to rebuild that state

Layouts are pure functions of the turn's calls, so every rollout derives the
same keys and the same chain for the same turn.

A one-call entry's key is exactly ToolCall.serialize() and its value is the raw
result, so a one-call turn is identical in every layout and in the legacy
single-call path. A group's key is a JSON list of serializations, which can
never equal a single call's key (a JSON object).
"""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from tvclient.tool_call import ToolCall

# Path entries are u16-length strings on the wire; longer keys are hashed.
MAX_KEY_BYTES = 60_000
ORDERS = ("sorted", "emitted")


def entry_key(calls: Sequence[ToolCall]) -> str:
    """Cache key of an entry: the call's serialization, or a JSON list of them."""
    if len(calls) == 1:
        key = calls[0].serialize()
    else:
        key = json.dumps([call.serialize() for call in calls])
    encoded = key.encode("utf-8")
    if len(encoded) > MAX_KEY_BYTES:
        return "sha256:" + hashlib.sha256(encoded).hexdigest()
    return key


@dataclass(frozen=True)
class TurnEntry:
    """One cache entry of a turn: the calls executed to produce its value."""

    key: str
    calls: Tuple[ToolCall, ...]
    mutates: bool

    @property
    def grouped(self) -> bool:
        return len(self.calls) > 1

    def encode(self, results: Sequence[str]) -> str:
        """The cached value for this entry's results (in self.calls order)."""
        if len(results) != len(self.calls):
            raise ValueError(f"expected {len(self.calls)} results, got {len(results)}")
        return json.dumps(list(results)) if self.grouped else results[0]

    def decode(self, value: str) -> List[str]:
        """This entry's results from a cached value; ValueError if malformed."""
        if not self.grouped:
            return [value]
        results = json.loads(value)
        if (
            not isinstance(results, list)
            or len(results) != len(self.calls)
            or not all(isinstance(result, str) for result in results)
        ):
            raise ValueError(f"malformed group value for {len(self.calls)} calls")
        return results


@dataclass(frozen=True)
class ChainEntry:
    """One step of the stateful chain: its path key and the writes that
    rebuild it (run concurrently) when the state must be replayed."""

    key: str
    replay_calls: Tuple[ToolCall, ...]


@dataclass(frozen=True)
class TurnPlan:
    entries: Tuple[TurnEntry, ...]
    # For each input call: (entry index, position in that entry's calls).
    call_map: Tuple[Tuple[int, int], ...]
    chain: Tuple[ChainEntry, ...]

    @property
    def write_entries(self) -> List[int]:
        return [index for index, entry in enumerate(self.entries) if entry.mutates]

    def results(self, entry_results: Sequence[Sequence[str]]) -> List[str]:
        """Per-call results in input order, from per-entry results."""
        return [entry_results[entry][position] for entry, position in self.call_map]


def _ordered(items: Sequence[Tuple[int, ToolCall]], order: str) -> List[Tuple[int, ToolCall]]:
    if order == "sorted":
        # Stable, so duplicates keep their emitted order relative to each other.
        return sorted(items, key=lambda item: item[1].serialize())
    return list(items)


def _distinct_entries(
    items: Sequence[Tuple[int, ToolCall]],
    entries: List[TurnEntry],
    call_map: Dict[int, Tuple[int, int]],
) -> Dict[str, int]:
    """Adds one single-call entry per distinct call (first appearance order)
    and maps every copy of a call onto it. Returns key -> entry index."""
    index_of: Dict[str, int] = {}
    for position, call in items:
        key = entry_key([call])
        if key not in index_of:
            index_of[key] = len(entries)
            entries.append(TurnEntry(key, (call,), call.will_mutate_state()))
        call_map[position] = (index_of[key], 0)
    return index_of


def _group_entry(
    items: Sequence[Tuple[int, ToolCall]],
    order: str,
    entries: List[TurnEntry],
    call_map: Dict[int, Tuple[int, int]],
) -> TurnEntry:
    """Adds one entry holding every item (duplicates kept)."""
    ordered = _ordered(items, order)
    calls = tuple(call for _, call in ordered)
    entry = TurnEntry(entry_key(calls), calls, any(c.will_mutate_state() for c in calls))
    for slot, (position, _) in enumerate(ordered):
        call_map[position] = (len(entries), slot)
    entries.append(entry)
    return entry


def _plan(entries: List[TurnEntry], call_map: Dict[int, Tuple[int, int]], n: int, chain) -> TurnPlan:
    return TurnPlan(tuple(entries), tuple(call_map[i] for i in range(n)), tuple(chain))


class TurnLayout(ABC):
    name: str = ""

    @abstractmethod
    def plan(self, calls: Sequence[ToolCall]) -> TurnPlan:
        ...


class PerCallLayout(TurnLayout):
    """Each distinct call is its own entry under the pre-turn prefix; the chain
    appends the turn's distinct writes one by one in sorted order.

    Highest reuse, but approximate for writes: it treats writes in a turn as
    independent, merges duplicate writes, and gives "W1 and W2 in one turn" the
    same chain as "W1, then W2 in the next turn".
    """

    name = "per_call"

    def plan(self, calls: Sequence[ToolCall]) -> TurnPlan:
        entries: List[TurnEntry] = []
        call_map: Dict[int, Tuple[int, int]] = {}
        _distinct_entries(list(enumerate(calls)), entries, call_map)
        writes = sorted((e for e in entries if e.mutates), key=lambda e: e.key)
        chain = [ChainEntry(e.key, e.calls) for e in writes]
        return _plan(entries, call_map, len(calls), chain)


class WholeTurnLayout(TurnLayout):
    """The whole turn is one entry; if it writes, it is also one chain step.
    Exact, but only an identical turn (same multiset of calls) hits."""

    name = "whole_turn"

    def __init__(self, order: str = "sorted"):
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        self.order = order

    def plan(self, calls: Sequence[ToolCall]) -> TurnPlan:
        entries: List[TurnEntry] = []
        call_map: Dict[int, Tuple[int, int]] = {}
        chain = []
        if calls:
            entry = _group_entry(list(enumerate(calls)), self.order, entries, call_map)
            writes = tuple(c for c in entry.calls if c.will_mutate_state())
            if writes:
                chain.append(ChainEntry(entry.key, writes))
        return _plan(entries, call_map, len(calls), chain)


class HybridLayout(TurnLayout):
    """The turn's writes are one group entry and one chain step; each distinct
    read is its own entry. Exact for state; reads running beside writes are
    keyed against the pre-turn state."""

    name = "hybrid"

    def __init__(self, order: str = "sorted"):
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        self.order = order

    def plan(self, calls: Sequence[ToolCall]) -> TurnPlan:
        entries: List[TurnEntry] = []
        call_map: Dict[int, Tuple[int, int]] = {}
        chain = []
        items = list(enumerate(calls))
        writes = [item for item in items if item[1].will_mutate_state()]
        if writes:
            group = _group_entry(writes, self.order, entries, call_map)
            chain.append(ChainEntry(group.key, group.calls))
        _distinct_entries([item for item in items if not item[1].will_mutate_state()], entries, call_map)
        return _plan(entries, call_map, len(calls), chain)


LAYOUTS = {
    PerCallLayout.name: PerCallLayout,
    WholeTurnLayout.name: WholeTurnLayout,
    HybridLayout.name: HybridLayout,
}


def make_layout(name: str, order: str = "sorted") -> TurnLayout:
    if name == PerCallLayout.name:
        return PerCallLayout()
    if name in LAYOUTS:
        return LAYOUTS[name](order)
    raise ValueError(f"unknown layout {name!r}; expected one of {sorted(LAYOUTS)}")
