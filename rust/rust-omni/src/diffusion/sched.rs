// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! CPU replay prototype for dense, non-interactive diffusion step batching.

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem;

pub type RequestId = u64;

#[derive(Debug, PartialEq, Eq)]
pub enum TerminalStatus {
    Completed,
    Aborted,
    Error,
}

/// An opaque compatibility key stands in for the Python sampling-parameter key.
pub struct Request {
    pub id: RequestId,
    pub batch_key: u64,
    pub step: u32,
    pub total_steps: u32,
    pub allow_mixed_step_phases: bool,
}

pub enum StepResult {
    Advanced(u32),
    Completed(u32),
    Aborted,
    Error,
}

struct RequestState {
    request: Request,
    terminal: Option<TerminalStatus>,
}

#[derive(Debug)]
pub struct Batch {
    pub new: Vec<RequestId>,
    pub cached: Vec<RequestId>,
    pub cleanup: HashSet<RequestId>,
    pub waiting: usize,
}

pub struct StepScheduler {
    capacity: usize,
    requests: HashMap<RequestId, RequestState>,
    waiting: VecDeque<RequestId>,
    running: Vec<RequestId>,
    pending_cleanup: HashSet<RequestId>,
}

impl StepScheduler {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            capacity,
            requests: HashMap::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            pending_cleanup: HashSet::new(),
        }
    }

    pub fn add(&mut self, request: Request) -> Result<(), &'static str> {
        if request.step >= request.total_steps {
            return Err("initial step must be smaller than total steps");
        }
        let id = request.id;
        let std::collections::hash_map::Entry::Vacant(entry) = self.requests.entry(id) else {
            return Err("request ID is already active");
        };
        entry.insert(RequestState {
            request,
            terminal: None,
        });
        self.waiting.push_back(id);
        Ok(())
    }

    pub fn schedule(&mut self) -> Batch {
        let cached = self.running.clone();
        let mut new = Vec::new();
        while let Some(&id) = self.waiting.front() {
            if self.running.len() == self.capacity || !self.compatible(id) {
                break;
            }
            self.waiting.pop_front();
            self.running.push(id);
            new.push(id);
        }
        Batch {
            new,
            cached,
            cleanup: mem::take(&mut self.pending_cleanup),
            waiting: self.waiting.len(),
        }
    }

    fn compatible(&self, id: RequestId) -> bool {
        let candidate = &self.requests[&id].request;
        self.running.iter().all(|id| {
            let running = &self.requests[id].request;
            running.batch_key == candidate.batch_key
                && ((running.step == 0) == (candidate.step == 0)
                    || (running.allow_mixed_step_phases && candidate.allow_mixed_step_phases))
        })
    }

    pub fn abort(&mut self, id: RequestId) {
        if let Some(state) = self.requests.get_mut(&id)
            && state.terminal.is_none()
        {
            state.terminal = Some(TerminalStatus::Aborted);
            self.running.retain(|&other| other != id);
            self.waiting.retain(|&other| other != id);
            self.pending_cleanup.insert(id);
        }
    }

    /// Update the scheduled rows. A scheduled row without a runner result fails.
    /// An abort made after dispatch wins over any result for that row.
    pub fn update(
        &mut self,
        batch: &Batch,
        results: &HashMap<RequestId, StepResult>,
    ) -> HashSet<RequestId> {
        let mut finished: HashSet<_> = batch
            .cleanup
            .iter()
            .copied()
            .filter(|id| self.terminal(*id).is_some())
            .collect();
        let mut newly_finished = HashSet::new();
        for &id in batch.new.iter().chain(&batch.cached) {
            let Some(state) = self.requests.get_mut(&id) else {
                continue;
            };
            if state.terminal.is_some() {
                if self.pending_cleanup.contains(&id) {
                    finished.insert(id);
                }
                continue;
            }
            let terminal = match results.get(&id) {
                Some(StepResult::Advanced(step)) => {
                    state.request.step = *step;
                    continue;
                }
                Some(StepResult::Completed(step)) => {
                    state.request.step = *step;
                    TerminalStatus::Completed
                }
                Some(StepResult::Aborted) => TerminalStatus::Aborted,
                Some(StepResult::Error) | None => TerminalStatus::Error,
            };
            state.terminal = Some(terminal);
            newly_finished.insert(id);
        }
        if !newly_finished.is_empty() {
            self.running.retain(|id| !newly_finished.contains(id));
            self.pending_cleanup.extend(&newly_finished);
            finished.extend(newly_finished);
        }
        finished
    }

    pub fn terminal(&self, id: RequestId) -> Option<&TerminalStatus> {
        self.requests.get(&id)?.terminal.as_ref()
    }

    pub fn pop_finished(&mut self, id: RequestId) {
        if self.terminal(id).is_some() {
            self.requests.remove(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(id: RequestId, key: u64, step: u32) -> Request {
        Request {
            id,
            batch_key: key,
            step,
            total_steps: 3,
            allow_mixed_step_phases: false,
        }
    }

    #[test]
    fn abort_during_batch_preserves_other_request() {
        let mut scheduler = StepScheduler::new(2);
        scheduler.add(request(1, 0, 0)).unwrap();
        scheduler.add(request(2, 0, 0)).unwrap();
        let first = scheduler.schedule();
        assert_eq!(first.new, [1, 2]);
        scheduler.abort(1);
        assert_eq!(
            scheduler.update(
                &first,
                &HashMap::from([(1, StepResult::Completed(1)), (2, StepResult::Advanced(1))])
            ),
            HashSet::from([1])
        );
        assert_eq!(scheduler.terminal(1), Some(&TerminalStatus::Aborted));
        scheduler.pop_finished(1);
        let second = scheduler.schedule();
        assert_eq!(second.cached, [2]);
        assert_eq!(second.cleanup, HashSet::from([1]));
        assert_eq!(
            scheduler.update(&second, &HashMap::from([(2, StepResult::Completed(2))])),
            HashSet::from([2])
        );
        assert_eq!(scheduler.terminal(2), Some(&TerminalStatus::Completed));
    }

    #[test]
    fn incompatible_head_blocks_later_compatible_request() {
        let mut scheduler = StepScheduler::new(4);
        scheduler.add(request(1, 0, 0)).unwrap();
        scheduler.add(request(2, 1, 0)).unwrap();
        scheduler.add(request(3, 0, 0)).unwrap();
        assert_eq!(scheduler.schedule().new, [1]);
        scheduler.abort(2);
        assert_eq!(scheduler.schedule().new, [3]);
    }

    #[test]
    fn rejects_duplicate_or_invalid_requests() {
        let mut scheduler = StepScheduler::new(2);
        assert!(scheduler.add(request(1, 0, 3)).is_err());
        scheduler.add(request(1, 0, 0)).unwrap();
        assert!(scheduler.add(request(1, 0, 1)).is_err());
        assert_eq!(scheduler.schedule().new, [1]);
    }
}
