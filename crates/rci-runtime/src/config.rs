use crate::RuntimeError;

/// Execution currently runs synchronously on one calling thread. Requests for
/// zero or multiple workers fail explicitly; no pool or hidden parallelism is
/// created. Independent caller-managed sessions may still run concurrently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerConfig {
    workers: usize,
}
impl Default for WorkerConfig {
    fn default() -> Self {
        Self { workers: 1 }
    }
}
impl WorkerConfig {
    pub fn new(workers: usize) -> Result<Self, RuntimeError> {
        if workers != 1 {
            return Err(RuntimeError::UnsupportedWorkerCount { requested: workers });
        }
        Ok(Self { workers })
    }
    pub fn workers(self) -> usize {
        self.workers
    }
}
