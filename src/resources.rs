#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResourceSnapshot {
    pub page_faults: i64,
    pub page_ins: i64,
    pub context_switches: i64,
    pub threads: i64,
}

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Default)]
pub(crate) struct ProcTaskInfo {
    virtual_size: u64,
    resident_size: u64,
    total_user: u64,
    total_system: u64,
    threads_user: u64,
    threads_system: u64,
    policy: i32,
    faults: i32,
    page_ins: i32,
    cow_faults: i32,
    messages_sent: i32,
    messages_received: i32,
    syscalls_mach: i32,
    syscalls_unix: i32,
    context_switches: i32,
    thread_count: i32,
    running_threads: i32,
    priority: i32,
}

#[cfg(target_os = "macos")]
#[link(name = "proc")]
unsafe extern "C" {
    fn proc_pidinfo(
        pid: std::os::raw::c_int,
        flavor: std::os::raw::c_int,
        arg: u64,
        buffer: *mut std::ffi::c_void,
        buffer_size: std::os::raw::c_int,
    ) -> std::os::raw::c_int;
}

pub(crate) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("GIGA_PROFILE_RESOURCES").is_some())
}

pub(crate) fn snapshot() -> Option<ResourceSnapshot> {
    if !enabled() {
        return None;
    }
    #[cfg(target_os = "macos")]
    {
        let mut info = ProcTaskInfo::default();
        // SAFETY: ProcTaskInfo has the macOS SDK layout, the buffer is valid for its full size,
        // and PROC_PIDTASKINFO (4) is the matching documented flavor.
        let size = unsafe {
            proc_pidinfo(
                std::process::id() as std::os::raw::c_int,
                4,
                0,
                &mut info as *mut ProcTaskInfo as *mut std::ffi::c_void,
                std::mem::size_of::<ProcTaskInfo>() as std::os::raw::c_int,
            )
        };
        if size != std::mem::size_of::<ProcTaskInfo>() as std::os::raw::c_int {
            return None;
        }
        return Some(ResourceSnapshot {
            page_faults: info.faults.into(),
            page_ins: info.page_ins.into(),
            context_switches: info.context_switches.into(),
            threads: info.thread_count.into(),
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

pub(crate) fn log_phase(
    run: u64,
    layer: usize,
    phase: &str,
    before: Option<ResourceSnapshot>,
    after: Option<ResourceSnapshot>,
) {
    if let (Some(before), Some(after)) = (before, after) {
        eprintln!(
            "GIGA_PHASE_RESOURCES run={run} layer={layer} phase={phase} page_faults={} page_ins={} context_switches={} threads={}",
            after.page_faults - before.page_faults,
            after.page_ins - before.page_ins,
            after.context_switches - before.context_switches,
            after.threads,
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn proc_task_info_matches_the_macos_sdk_layout() {
    assert_eq!(std::mem::size_of::<ProcTaskInfo>(), 96);
    assert_eq!(std::mem::offset_of!(ProcTaskInfo, faults), 52);
    assert_eq!(std::mem::offset_of!(ProcTaskInfo, page_ins), 56);
    assert_eq!(std::mem::offset_of!(ProcTaskInfo, context_switches), 80);
    assert_eq!(std::mem::offset_of!(ProcTaskInfo, thread_count), 84);
}
