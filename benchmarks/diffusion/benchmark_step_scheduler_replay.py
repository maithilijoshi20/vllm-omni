# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Replay dense diffusion StepScheduler decisions in Python and Rust.

Build the Rust example from the workspace, then run from the repository root:

    cargo build --manifest-path rust/Cargo.toml --locked --release -p rust-omni --example replay_step_scheduler
    python -m benchmarks.diffusion.benchmark_step_scheduler_replay

The benchmark times schedule() only. Request construction, step updates,
fixture encoding, subprocess startup and model execution are outside the timer.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import DiffusionRequestStatus, StepScheduler
from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_STATUS = {
    DiffusionRequestStatus.FINISHED_COMPLETED: "completed",
    DiffusionRequestStatus.FINISHED_ABORTED: "aborted",
    DiffusionRequestStatus.FINISHED_ERROR: "error",
}


class PythonReplay:
    def __init__(self, capacity: int, *, report: bool) -> None:
        self.scheduler = StepScheduler()
        self.scheduler.initialize(
            SimpleNamespace(
                diffusion_attention_schedule=None,
                stage_role=None,
                model_stage=None,
                model_class_name=None,
                max_num_seqs=capacity,
                omni_kv_config={},
                diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            )
        )
        self.report = report
        self.elapsed_ns = 0
        self.observations: list[str] = []
        self.batch: DiffusionSchedulerOutput | None = None

    def run(self, event: str) -> None:
        operation, *fields = event.split()
        if operation == "add":
            request_id, key, step, total, mixed = fields
            request = OmniDiffusionRequest(
                prompt="scheduler replay",
                sampling_params=OmniDiffusionSamplingParams(
                    width=64, height=64 * (int(key) + 1), step_index=int(step), num_inference_steps=int(total)
                ),
                request_id=request_id,
                allow_mixed_step_phases=mixed == "true",
            )
            self.scheduler.add_request(request)
        elif operation == "abort":
            self.scheduler.finish_requests(fields[0], DiffusionRequestStatus.FINISHED_ABORTED)
        elif operation == "schedule":
            start = perf_counter_ns()
            self.batch = self.scheduler.schedule()
            self.elapsed_ns += perf_counter_ns() - start
            if self.report:
                new = [int(row.request_id) for row in self.batch.scheduled_new_reqs]
                cached = [int(row) for row in self.batch.scheduled_cached_reqs.request_ids]
                cleanup = sorted(map(int, self.batch.finished_req_ids))
                self.observations.append(f"batch {new} {cached} {cleanup} {self.batch.num_waiting_reqs}")
        elif operation == "update":
            assert self.batch is not None
            outputs = []
            for request_id, step, status in zip(fields[::3], fields[1::3], fields[2::3], strict=True):
                result = None
                if status == "aborted":
                    result = DiffusionOutput(output=None, aborted=True)
                elif status == "error":
                    result = DiffusionOutput(output=None, error="fixture runner error")
                outputs.append(RunnerOutput(request_id, int(step), status == "completed", result))
            finished = self.scheduler.update_from_output(self.batch, BatchRunnerOutput(outputs))
            self.batch = None
            if self.report:
                terminal = "terminal"
                for request_id in sorted(finished, key=int):
                    state = self.scheduler.get_request_state(request_id)
                    assert state is not None
                    terminal += f" {request_id} {_STATUS[state.status]}"
                self.observations.append(terminal)
            for request_id in finished:
                self.scheduler.pop_request_state(request_id)
        else:
            raise ValueError(f"unknown fixture event {operation}")


def edge_case_trace() -> list[str]:
    return [
        "add 1 0 0 3 false",
        "add 2 0 0 3 false",
        "add 3 1 0 3 false",
        "add 4 0 0 3 false",
        "schedule",
        "abort 1",
        "update 1 1 running 2 1 running",
        "schedule",  # Incompatible FIFO head blocks 4.
        "abort 3",
        "update 2 2 running",
        "schedule",  # Request 4 cannot join a cached row past the first step.
        "update 2 3 completed",
        "schedule",
        "update",  # Missing output for request 4.
        "add 5 0 1 3 true",
        "add 6 0 0 3 true",
        "schedule",  # Mixed initial and continuing rows can opt in.
        "update 5 2 aborted 6 1 error",
        "add 5 0 0 1 true",  # Reuse an ID while worker cleanup is pending.
        "schedule",
        "update 5 1 completed",
        "schedule",
        "update",
    ]


def load_trace(depth: int, capacity: int) -> list[str]:
    """Capture a fixed workload once, then run both implementations on its events."""
    replay = PythonReplay(capacity, report=False)
    events: list[str] = []
    steps: dict[str, int] = {}

    def act(event: str) -> None:
        events.append(event)
        replay.run(event)

    for request_id in range(depth):
        act(f"add {request_id} {request_id // 11 % 2} 0 4 true")
        steps[str(request_id)] = 0

    tick = 0
    while replay.scheduler.has_requests():
        act("schedule")
        assert replay.batch is not None
        rows = []
        for request_id in replay.batch.scheduled_request_ids:
            if steps[request_id] == 0 and int(request_id) % 7 == 0:
                act(f"abort {request_id}")
            steps[request_id] += 1
            step = steps[request_id]
            status = "completed" if step == 4 else "running"
            rows.append(f"{request_id} {step} {status}")
        act(" ".join(["update", *rows]))
        if tick < 3:
            request_id = depth + tick
            act(f"add {request_id} 0 0 4 true")
            steps[str(request_id)] = 0
        tick += 1
    return events


def check_replay(binary: Path, capacity: int, events: list[str], repeats: int) -> tuple[int, float, float]:
    schedule_count = events.count("schedule")
    rust = subprocess.run(
        [str(binary.resolve()), str(repeats)],
        input="\n".join([str(capacity), *events]) + "\n",
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout.splitlines()
    python = PythonReplay(capacity, report=True)
    for event in events:
        python.run(event)
    observations = rust[: 2 * schedule_count]
    for index, (expected, actual) in enumerate(zip(python.observations, observations, strict=True)):
        if expected != actual:
            raise AssertionError(f"tick {index // 2}: expected {expected}, got {actual}")

    rust_samples = [int(line.removeprefix("elapsed ")) for line in rust[2 * schedule_count :]]
    if len(rust_samples) != repeats:
        raise AssertionError(f"expected {repeats} Rust timings, got {len(rust_samples)}")
    python_samples = []
    for _ in range(repeats):
        python = PythonReplay(capacity, report=False)
        for event in events:
            python.run(event)
        python_samples.append(python.elapsed_ns)

    return schedule_count, median(python_samples) / schedule_count / 1000, median(rust_samples) / schedule_count / 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("rust/target/release/examples/replay_step_scheduler"))
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    ticks, _, _ = check_replay(args.binary, 4, edge_case_trace(), args.repeats)
    print(f"Edge cases: {ticks} ticks matched Python")
    print("Queue depth | Capacity | Matched ticks | Python us/schedule | Rust us/schedule")
    for depth in (8, 32, 128, 512):
        capacity = 8
        ticks, python_us, rust_us = check_replay(args.binary, capacity, load_trace(depth, capacity), args.repeats)
        print(f"{depth:11} | {capacity:8} | {ticks:13} | {python_us:18.3f} | {rust_us:16.3f}")


if __name__ == "__main__":
    main()
