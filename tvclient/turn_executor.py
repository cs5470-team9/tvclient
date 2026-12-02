"""Executes one turn of concurrent tool calls through the cache.

TvcacheToolExecutor.lookup_or_execute_turn builds a TurnRun per turn. The
executor's layout maps the turn onto entries (claimed under the pre-turn
prefix) and a chain (how the post-turn state extends that prefix).

Rules that keep the live sandbox's state sound:
  - A turn's writes run as a unit: the live sandbox runs all of them or none.
    If any write entry must be executed, every write entry is executed
    locally; entries this rollout doesn't own are run for state only and
    never published or inserted.
  - Replays (catch-up of the chain) never write cache values.
  - After a turn without a failed write, the chain nodes that are not entries
    are inserted without values; then a snapshot may attach to the last chain
    node, but only if this rollout executed the writes.
  - A raise or cancellation fails every owned claim not yet completed and
    discards the sandbox, whose state is then unknown.
  - Waits that end without a value are claimed again, for at most MAX_ROUNDS
    rounds; in the final round a pending entry is executed locally.
  - A failed write ("Failed to execute") is never cached, and the rollout
    never reads or writes the cache below the chain that contains it: its
    later turns run uncached, so no result computed on a failed state can be
    served to another rollout.
"""

import asyncio
import contextlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from tvclient.client import FindResult
from tvclient.protocol import CLAIM_OWNER, CLAIM_PENDING, CLAIM_READY, FindResponse
from tvclient.sandbox import Sandbox
from tvclient.tool_call import ToolCall
from tvclient.turn_layout import ChainEntry, TurnPlan

if TYPE_CHECKING:
    from tvclient.executor import TvcacheToolExecutor

MAX_ROUNDS = 3
FAILED_PREFIX = "Failed to execute"

# How an entry is executed in a round.
OWN = "own"  # this connection owns the claim: publish the value
INSERT = "insert"  # prefix not cached (or no claim exists): plain insert
LOCAL = "local"  # run for this rollout only: never written to the cache


@dataclass(frozen=True)
class CallOutcome:
    value: str
    # hit: served from the cache; waited: served by waiting on another
    # rollout's execution; miss: executed by this rollout.
    status: str
    # True for the one call that ran the execution; False for hits, waits, and
    # duplicates merged onto another call's execution.
    executed: bool
    # True if this rollout executed the entry as the claim's owner.
    owned: bool


@dataclass(frozen=True)
class TurnResult:
    outcomes: List[CallOutcome]  # one per input call, in input order
    replays: int  # calls re-run to rebuild the sandbox before this turn's calls

    @property
    def values(self) -> List[str]:
        return [outcome.value for outcome in self.outcomes]


class TurnRun:
    def __init__(
        self,
        executor: "TvcacheToolExecutor",
        chain: List[ChainEntry],
        plan: TurnPlan,
        uncached: bool = False,
    ):
        self.ex = executor
        self.uncached = uncached
        self.chain = chain  # the rollout's chain before this turn
        self.prefix = [step.key for step in chain]
        self.plan = plan
        n = len(plan.entries)
        self.results: List[Optional[List[str]]] = [None] * n
        self.status: List[Optional[str]] = [None] * n
        self.owned = [False] * n
        # entry index -> generation of a claim this rollout has not completed.
        self.unpublished: Dict[int, int] = {}
        self.environment: Optional[Sandbox] = None
        self.writes_done = False  # this turn's writes ran in the live sandbox
        self.write_failed = False
        self.write_seconds = 0.0
        self.replays = 0

    # ------------------------------------------------------------------ run

    async def run(self) -> TurnResult:
        deadline = time.monotonic() + self.ex.max_wait_seconds
        unresolved = list(range(len(self.plan.entries)))
        try:
            if self.uncached:
                await self._run_uncached()
                return self._result()
            for round_index in range(MAX_ROUNDS):
                final = round_index == MAX_ROUNDS - 1 or time.monotonic() >= deadline
                unresolved = await self._round(unresolved, final, deadline)
                if not unresolved:
                    break
            if unresolved:  # cannot happen: the final round never waits
                raise RuntimeError(f"turn entries unresolved after {MAX_ROUNDS} rounds")
            await self._finish_chain()
        except BaseException:
            await self._abort()
            raise
        if self.write_failed:
            self.ex._tainted_chain = self.prefix + [step.key for step in self.plan.chain]
        return self._result()

    async def _run_uncached(self) -> None:
        """Executes every entry locally on the live state, touching no cache
        entries (the rollout's chain contains a failed write)."""
        ex = self.ex
        modes = {index: (LOCAL, None) for index in range(len(self.plan.entries))}
        no_lease = FindResult(ex.client, ex.task_name, FindResponse(None, None, None))
        environment, depth = await ex._acquire_environment_at(
            no_lease, [step.key for step in self.chain]
        )
        self.environment = environment
        ex.logger.debug(
            f"[TURN]: depth {len(self.prefix)} below a failed write; executing "
            f"uncached for rollout {ex.rollout_id}"
        )
        await self._execute(environment, depth, self.chain, modes, bool(self.plan.write_entries))

    async def _round(self, indices: List[int], final: bool, deadline: float) -> List[int]:
        """Claims the given entries, executes what this rollout must, waits on
        the rest, and returns the entries whose wait ended without a value."""
        ex = self.ex
        entries = self.plan.entries
        modes: Dict[int, Tuple[str, Optional[int]]] = {}
        waits: List[int] = []
        environment, depth, target = None, 0, self._target()

        keys = [entries[index].key for index in indices]
        async with await ex.client.claim(ex.task_name, self.prefix, keys) as claimed:
            for index, outcome in zip(indices, claimed.outcomes):
                if outcome.status == CLAIM_READY:
                    try:
                        self._resolve(index, entries[index].decode(outcome.value), "hit")
                    except ValueError:
                        modes[index] = (LOCAL, None)
                elif outcome.status == CLAIM_OWNER:
                    modes[index] = (OWN, outcome.generation)
                    self.unpublished[index] = outcome.generation
                    ex.total_owned += 1
                elif outcome.status == CLAIM_PENDING:
                    if final:
                        modes[index] = (LOCAL, None)
                    else:
                        waits.append(index)
                else:  # missing: the prefix is not cached
                    modes[index] = (INSERT, None)

            run_writes = not self.writes_done and any(entries[i].mutates for i in modes)
            if run_writes:
                # Writes run as a unit, so the live state stays on the chain.
                for index in self.plan.write_entries:
                    if index not in modes:
                        modes[index] = (LOCAL, None)
                        if index in waits:
                            waits.remove(index)
            assert not (self.writes_done and any(entries[i].mutates for i in waits)), \
                "a write entry cannot be waited on after the writes ran"

            self._log_round(indices, claimed.outcomes, modes, waits)
            if modes:
                # Under the lease, so a forked snapshot cannot be reclaimed mid-fork.
                environment, depth = await ex._acquire_environment_at(
                    claimed, [step.key for step in target]
                )
                self.environment = environment

        execute = (
            asyncio.ensure_future(self._execute(environment, depth, target, modes, run_writes))
            if modes else None
        )
        wait = asyncio.ensure_future(self._wait(waits, deadline)) if waits else None
        try:
            if execute is not None:
                await execute
            return await wait if wait is not None else []
        finally:
            pending = [task for task in (execute, wait) if task is not None and not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    def _target(self) -> List[ChainEntry]:
        """The state this turn's calls execute on."""
        if self.writes_done:
            return self.chain + list(self.plan.chain)
        return self.chain

    # ------------------------------------------------------------ execution

    async def _execute(
        self,
        environment: Sandbox,
        depth: int,
        target: List[ChainEntry],
        modes: Dict[int, Tuple[str, Optional[int]]],
        run_writes: bool,
    ) -> None:
        ex = self.ex
        fork_cost_ms = await ex.snapshot_policy.prime()
        if fork_cost_ms is not None:
            ex.logger.debug(
                f"[ENV]: Server fork cost for task {ex.task_name} is "
                f"{fork_cost_ms} ms for rollout {ex.rollout_id}"
            )
        for step in target[depth:]:
            await self._replay(environment, step)

        outcomes = await asyncio.gather(
            *(self._run_entry(environment, index, *mode) for index, mode in modes.items()),
            return_exceptions=True,
        )
        errors = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
        if errors:
            raise errors[0]

        if run_writes:
            self.writes_done = True
            ex.sandbox_history = [step.key for step in target] + [step.key for step in self.plan.chain]
            # Replaying the turn would re-pay its slowest write (they run concurrently).
            ex.snapshot_policy.record_execution(self.write_seconds)

    async def _replay(self, environment: Sandbox, step: ChainEntry) -> None:
        """Re-runs one chain step's writes to move the sandbox forward."""
        ex = self.ex
        st = time.perf_counter()
        runs = await asyncio.gather(
            *(self._execute_call(environment, call) for call in step.replay_calls),
            return_exceptions=True,
        )
        self.replays += len(step.replay_calls)
        errors = [run for run in runs if isinstance(run, BaseException)]
        if errors:
            raise errors[0]
        ex.snapshot_policy.record_execution(time.perf_counter() - st)
        ex.sandbox_history.append(step.key)
        ex.logger.debug(
            f"[TURN REPLAY]: Replayed chain step at depth {len(ex.sandbox_history)} "
            f"({len(step.replay_calls)} calls) for rollout {ex.rollout_id}"
        )

    async def _run_entry(
        self, environment: Sandbox, index: int, mode: str, generation: Optional[int]
    ) -> None:
        ex = self.ex
        entry = self.plan.entries[index]
        path = self.prefix + [entry.key]
        runs = await asyncio.gather(
            *(self._execute_call(environment, call) for call in entry.calls),
            return_exceptions=True,
        )
        errors = [run for run in runs if isinstance(run, BaseException)]
        if errors:
            if mode == OWN:
                await self._fail(index)
            raise errors[0]

        values = [value for value, _ in runs]
        seconds = max(elapsed for _, elapsed in runs)
        failed = any(value.startswith(FAILED_PREFIX) for value in values)
        if entry.mutates:
            self.write_seconds = max(self.write_seconds, seconds)
            self.write_failed = self.write_failed or failed

        if mode == OWN:
            if failed:
                await self._fail(index)
            else:
                # Completing the claim wakes every rollout waiting on it.
                result = await ex.client.publish(
                    ex.task_name, path, generation, entry.encode(values), None,
                    runtime=ex._runtime_ms(seconds), ttl=ex.ttl,
                )
                self.unpublished.pop(index, None)
                if not result.value_inserted:
                    ex.logger.debug(f"Publish rejected for a turn entry for rollout {ex.rollout_id}")
        elif mode == INSERT and not failed:
            await ex.client.insert(
                ex.task_name, path, entry.encode(values), None,
                runtime=ex._runtime_ms(seconds), ttl=ex.ttl,
            )
        if failed:
            ex.logger.debug(
                f"[TOOL EXEC]: Not caching failed turn entry for rollout {ex.rollout_id}"
            )
        self._resolve(index, values, "miss", owned=mode == OWN)

    async def _execute_call(self, environment: Sandbox, call: ToolCall) -> Tuple[str, float]:
        self.ex.total_executions += 1
        st = time.perf_counter()
        value = await environment.execute(call)
        elapsed = time.perf_counter() - st
        self.ex.logger.debug(
            f"[TOOL EXEC]: Executed tool call {call.serialize()} "
            f"in {elapsed} seconds for rollout {self.ex.rollout_id}"
        )
        return value, elapsed

    # -------------------------------------------------------------- waiting

    async def _wait(self, waits: List[int], deadline: float) -> List[int]:
        ex = self.ex
        entries = self.plan.entries
        values = await ex._wait_for_owners(
            self.prefix, [entries[i].key for i in waits], ex._waiting_client(), deadline
        )
        leftovers = []
        for index, value in zip(waits, values):
            if value is None:
                leftovers.append(index)
                continue
            try:
                self._resolve(index, entries[index].decode(value), "waited")
            except ValueError:
                leftovers.append(index)
                continue
            ex.total_waits += 1
        if leftovers:
            ex.logger.debug(
                f"[WAIT]: {len(leftovers)} turn entries got no result from their owners; "
                f"claiming again for rollout {ex.rollout_id}"
            )
        return leftovers

    # ---------------------------------------------------------- after turn

    async def _finish_chain(self) -> None:
        """Adds the post-turn chain to the cache and maybe snapshots it."""
        ex = self.ex
        keys = [step.key for step in self.plan.chain]
        if not keys or self.write_failed:
            return
        entry_keys = {entry.key for entry in self.plan.entries}
        for depth in range(1, len(keys) + 1):
            if depth == 1 and keys[0] in entry_keys:
                continue  # the entry itself, already claimed
            # Value-less and idempotent; fails harmlessly if the parent is gone.
            await ex.client.insert(
                ex.task_name, self.prefix + keys[:depth], None, None, runtime=0, ttl=ex.ttl
            )

        full_chain = self.prefix + keys
        if not (
            self.writes_done
            and self.environment is not None
            and ex.rollout_sandbox is self.environment
            and ex.sandbox_history == full_chain
            and ex.snapshot_policy.should_snapshot()
        ):
            return
        unsnapshotted_runtime = ex.snapshot_policy.unsnapshotted_runtime
        fst = time.perf_counter()
        stored_copy = await self.environment.fork()
        fet = time.perf_counter()
        await ex.snapshot_policy.observe_fork(fet - fst)
        sandbox_id = stored_copy.get_id()
        ex.snapshot_policy.reset()
        result = await ex.client.insert(
            ex.task_name, full_chain, None, sandbox_id, runtime=0, ttl=ex.ttl
        )
        ex.logger.debug(
            f"[ENV]: Storing turn fork {sandbox_id} after {unsnapshotted_runtime:.2f} seconds "
            f"of un-checkpointed runtime (fork took {fet - fst:.2f} seconds) "
            f"for rollout {ex.rollout_id}"
        )
        if not result.sandbox_inserted:
            ex.logger.debug(f"[ENV]: Discarding orphan fork {sandbox_id}")
            ex._schedule_stop(ex.tool_call_env_class(task_name=ex.task_name, env_id=sandbox_id))

    async def _abort(self) -> None:
        """Fails every claim this rollout still owns and discards the sandbox,
        whose state is unknown after a raise or cancellation."""
        for index in list(self.unpublished):
            await self._fail(index)
        if self.environment is not None and self.ex.rollout_sandbox is self.environment:
            self.ex.logger.debug(
                f"[TOOL EXEC]: Turn aborted; discarding environment "
                f"{self.environment.get_id()} for rollout {self.ex.rollout_id}"
            )
            self.ex._schedule_stop(self.environment)
            self.ex.rollout_sandbox = None
            self.ex.sandbox_history = []
            self.ex.snapshot_policy.reset()

    async def _fail(self, index: int) -> None:
        generation = self.unpublished.pop(index, None)
        if generation is None:
            return
        path = self.prefix + [self.plan.entries[index].key]
        with contextlib.suppress(Exception):
            await self.ex._fail_claim(path, generation)

    # -------------------------------------------------------------- results

    def _resolve(self, index: int, results: List[str], status: str, owned: bool = False) -> None:
        self.results[index] = results
        self.status[index] = status
        self.owned[index] = owned

    def _result(self) -> TurnResult:
        outcomes = []
        seen = set()
        for slot in self.plan.call_map:
            entry, position = slot
            status = self.status[entry]
            executed = status == "miss" and slot not in seen
            seen.add(slot)
            outcomes.append(
                CallOutcome(self.results[entry][position], status, executed, self.owned[entry])
            )
        return TurnResult(outcomes, self.replays)

    def _log_round(self, indices, outcomes, modes, waits) -> None:
        ex = self.ex
        names = {CLAIM_READY: "ready", CLAIM_OWNER: "owner", CLAIM_PENDING: "pending"}
        summary = ", ".join(
            f"{index}:{names.get(outcome.status, 'missing')}" for index, outcome in zip(indices, outcomes)
        )
        ex.logger.debug(
            f"[TURN]: depth {len(self.prefix)} claim [{summary}] executing {sorted(modes)} "
            f"waiting {waits} for rollout {ex.rollout_id}"
        )
