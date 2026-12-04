//! Safe, Linux current-thread affinity operations through pinned rustix APIs.
//! Other platforms fail explicitly. CPU masks larger than rustix's fixed mask
//! fail rather than truncate. Binding affects only the calling thread; it does
//! not place/migrate memory, change other threads or grant CPU exclusivity.
use std::{fmt, io};
#[derive(Debug)]
pub enum AffinityError {
    UnsupportedPlatform,
    CpuOutOfRange {
        cpu: usize,
    },
    CpuNotAllowed {
        cpu: usize,
    },
    Verification {
        requested: usize,
        observed: Vec<usize>,
    },
    Io(io::Error),
}
impl fmt::Display for AffinityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform => write!(f, "CPU affinity is supported only on Linux"),
            Self::CpuOutOfRange { cpu } => {
                write!(f, "CPU {cpu} exceeds the supported affinity mask")
            }
            Self::CpuNotAllowed { cpu } => {
                write!(f, "CPU {cpu} is outside the calling thread's allowed mask")
            }
            Self::Verification {
                requested,
                observed,
            } => write!(
                f,
                "requested CPU {requested}, observed affinity {observed:?}"
            ),
            Self::Io(e) => write!(f, "thread affinity: {e}"),
        }
    }
}
impl std::error::Error for AffinityError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Io(e) = self {
            Some(e)
        } else {
            None
        }
    }
}
/// Current thread's kernel-allowed CPUs, not all online host CPUs or a CPU quota.
pub fn current_thread_cpus() -> Result<Vec<usize>, AffinityError> {
    #[cfg(target_os = "linux")]
    {
        use rustix::process::{CpuSet, sched_getaffinity};
        let mask = sched_getaffinity(None).map_err(|e| AffinityError::Io(e.into()))?;
        Ok((0..CpuSet::MAX_CPU)
            .filter(|&cpu| mask.is_set(cpu))
            .collect())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(AffinityError::UnsupportedPlatform)
    }
}
/// CPU executing the current thread at this instant; it can change immediately
/// unless the thread has a verified singleton mask.
pub fn current_cpu_id() -> Result<usize, AffinityError> {
    #[cfg(target_os = "linux")]
    {
        Ok(rustix::process::sched_getcpu())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(AffinityError::UnsupportedPlatform)
    }
}
/// Bind only this thread to one currently allowed CPU and read the mask back.
/// An error after setting the mask can leave affinity changed; worker startup
/// must terminate that thread on failure. Hotplug/cpuset changes can later alter
/// a successful binding. No restoring guard or external thread ID is exposed.
pub fn bind_current_thread(cpu: usize) -> Result<Vec<usize>, AffinityError> {
    #[cfg(target_os = "linux")]
    {
        use rustix::process::{CpuSet, sched_setaffinity};
        if cpu >= CpuSet::MAX_CPU {
            return Err(AffinityError::CpuOutOfRange { cpu });
        }
        if !current_thread_cpus()?.contains(&cpu) {
            return Err(AffinityError::CpuNotAllowed { cpu });
        }
        let mut mask = CpuSet::new();
        mask.set(cpu);
        sched_setaffinity(None, &mask).map_err(|e| AffinityError::Io(e.into()))?;
        let observed = current_thread_cpus()?;
        if observed != [cpu] {
            return Err(AffinityError::Verification {
                requested: cpu,
                observed,
            });
        }
        Ok(observed)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
        Err(AffinityError::UnsupportedPlatform)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    fn binding_is_read_back_in_an_isolated_thread_without_changing_caller() {
        let original = current_thread_cpus().unwrap();
        assert!(!original.is_empty());
        let cpu = original[0];
        std::thread::spawn(move || {
            assert_eq!(bind_current_thread(cpu).unwrap(), [cpu]);
            assert_eq!(current_cpu_id().unwrap(), cpu);
        })
        .join()
        .unwrap();
        assert_eq!(current_thread_cpus().unwrap(), original);
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn out_of_range_and_disallowed_cpus_do_not_change_the_mask() {
        let original = current_thread_cpus().unwrap();
        assert!(matches!(
            bind_current_thread(usize::MAX),
            Err(AffinityError::CpuOutOfRange { .. })
        ));
        let disallowed = (0..rustix::process::CpuSet::MAX_CPU).find(|cpu| !original.contains(cpu));
        if let Some(cpu) = disallowed {
            assert!(matches!(
                bind_current_thread(cpu),
                Err(AffinityError::CpuNotAllowed { .. })
            ));
        }
        assert_eq!(current_thread_cpus().unwrap(), original);
    }
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn other_platforms_fail_explicitly() {
        assert!(matches!(
            current_thread_cpus(),
            Err(AffinityError::UnsupportedPlatform)
        ));
        assert!(matches!(
            bind_current_thread(0),
            Err(AffinityError::UnsupportedPlatform)
        ));
    }
}
