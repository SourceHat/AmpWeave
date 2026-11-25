use anyhow::Result;
use std::{
    os::unix::process::{CommandExt, ExitStatusExt},
    process::{Child, Command, ExitStatus},
    time::{Duration, Instant},
};
use tokio::signal::unix::{Signal, SignalKind, signal};

pub struct Stop {
    interrupt: Signal,
    terminate: Signal,
}

impl Stop {
    pub fn listen() -> Result<Self> {
        Ok(Self {
            interrupt: signal(SignalKind::interrupt())?,
            terminate: signal(SignalKind::terminate())?,
        })
    }

    pub async fn wait(&mut self) {
        tokio::select! {
            _ = self.interrupt.recv() => {},
            _ = self.terminate.recv() => {},
        }
    }
}

pub struct ManagedChild {
    child: Child,
    stopped: bool,
}

impl ManagedChild {
    pub fn spawn(command: &mut Command) -> Result<Self> {
        Ok(Self {
            child: command.process_group(0).spawn()?,
            stopped: false,
        })
    }

    pub fn status(&mut self) -> Result<Option<ExitStatus>> {
        let status = self.child.try_wait()?;
        if status.is_some() {
            // A launcher may exit while its worker processes are still in the group.
            self.signal(libc::SIGKILL);
            self.stopped = true;
        }
        Ok(status)
    }

    pub async fn stop(&mut self) -> Result<ExitStatus> {
        // Let the launcher drain its own workers before forcing group cleanup.
        if let Some(status) = self.status()? {
            return Ok(status);
        }
        unsafe { libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM) };
        let start = Instant::now();
        loop {
            if let Some(status) = self.status()? {
                return Ok(status);
            }
            if start.elapsed() >= Duration::from_secs(10) {
                self.signal(libc::SIGKILL);
                let status = self.child.wait()?;
                self.stopped = true;
                return Ok(status);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    fn signal(&self, signal: libc::c_int) {
        // The process group was created by spawn(), with the child's PID as its ID.
        if !self.stopped {
            unsafe { libc::killpg(self.child.id() as libc::pid_t, signal) };
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        if !self.stopped {
            self.signal(libc::SIGKILL);
            let _ = self.child.wait();
        }
    }
}

pub fn exit_code(status: ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| -status.signal().unwrap_or(1))
}
