// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Read one fixture from stdin and print the ordered observations from each tick.

use rust_omni::diffusion::sched::{
    Batch, Request, RequestId, StepResult, StepScheduler, TerminalStatus,
};
use std::collections::HashMap;
use std::hint::black_box;
use std::io::{self, Read};
use std::time::{Duration, Instant};

enum Event {
    Add(u64, u64, u32, u32, bool),
    Abort(u64),
    Schedule,
    Update(HashMap<RequestId, StepResult>),
}

fn parse_event(line: &str) -> Event {
    let fields: Vec<_> = line.split_whitespace().collect();
    match fields.as_slice() {
        ["add", id, key, step, total, mixed] => Event::Add(
            id.parse().unwrap(),
            key.parse().unwrap(),
            step.parse().unwrap(),
            total.parse().unwrap(),
            mixed.parse().unwrap(),
        ),
        ["abort", id] => Event::Abort(id.parse().unwrap()),
        ["schedule"] => Event::Schedule,
        ["update", rows @ ..] => {
            let (rows, remainder) = rows.as_chunks::<3>();
            assert!(remainder.is_empty());
            Event::Update(
                rows.iter()
                    .map(|row| {
                        let step = row[1].parse().unwrap();
                        let result = match row[2] {
                            "running" => StepResult::Advanced(step),
                            "completed" => StepResult::Completed(step),
                            "aborted" => StepResult::Aborted,
                            "error" => StepResult::Error,
                            _ => panic!("invalid runner result"),
                        };
                        (row[0].parse().unwrap(), result)
                    })
                    .collect(),
            )
        }
        _ => panic!("invalid fixture event: {line}"),
    }
}

fn replay(capacity: usize, events: &[Event], report: bool) -> Duration {
    let mut scheduler = StepScheduler::new(capacity);
    let mut batch: Option<Batch> = None;
    let mut elapsed = Duration::ZERO;
    for event in events {
        match event {
            Event::Add(id, key, step, total, mixed) => scheduler
                .add(Request {
                    id: *id,
                    batch_key: *key,
                    step: *step,
                    total_steps: *total,
                    allow_mixed_step_phases: *mixed,
                })
                .unwrap(),
            Event::Abort(id) => scheduler.abort(*id),
            Event::Schedule => {
                let start = Instant::now();
                let output = black_box(scheduler.schedule());
                elapsed += start.elapsed();
                if report {
                    let mut cleanup: Vec<_> = output.cleanup.iter().copied().collect();
                    cleanup.sort_unstable();
                    println!(
                        "batch {:?} {:?} {:?} {}",
                        output.new, output.cached, cleanup, output.waiting
                    );
                }
                assert!(batch.replace(output).is_none());
            }
            Event::Update(results) => {
                let finished = scheduler.update(&batch.take().unwrap(), results);
                if report {
                    let mut terminal: Vec<_> = finished.iter().copied().collect();
                    terminal.sort_unstable();
                    print!("terminal");
                    for id in terminal {
                        let status = match scheduler.terminal(id).unwrap() {
                            TerminalStatus::Completed => "completed",
                            TerminalStatus::Aborted => "aborted",
                            TerminalStatus::Error => "error",
                        };
                        print!(" {id} {status}");
                    }
                    println!();
                }
                for id in finished {
                    scheduler.pop_finished(id);
                }
            }
        }
    }
    assert!(batch.is_none());
    elapsed
}

fn main() {
    let repeats = std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut lines = input.lines();
    let capacity = lines.next().unwrap().parse::<usize>().unwrap();
    let events: Vec<_> = lines.map(parse_event).collect();
    replay(capacity, &events, true);
    for _ in 0..repeats {
        println!("elapsed {}", replay(capacity, &events, false).as_nanos());
    }
}
