use axum::response::{IntoResponse, Response};
use std::fmt::{Display, Write};

pub(crate) struct Prometheus(String);

impl Prometheus {
    pub(crate) fn new(ready: bool) -> Self {
        let mut out = Self(String::new());
        out.scalar("ready", u64::from(ready));
        out
    }

    pub(crate) fn scalar(&mut self, name: &str, value: u64) {
        self.family(name, [("", value)]);
    }

    pub(crate) fn family(
        &mut self,
        name: &str,
        samples: impl IntoIterator<Item = (impl Display, u64)>,
    ) {
        let kind = if name.ends_with("_total") {
            "counter"
        } else {
            "gauge"
        };
        let _ = writeln!(self.0, "# TYPE ampweave_{name} {kind}");
        for (labels, value) in samples {
            let _ = writeln!(self.0, "ampweave_{name}{labels} {value}");
        }
    }

    pub(crate) fn response(self) -> Response {
        ([("content-type", "text/plain; version=0.0.4")], self.0).into_response()
    }
}

#[cfg(feature = "native")]
pub(crate) mod jobs {
    use super::Prometheus;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy, Default)]
    pub(crate) struct Counts {
        pub(crate) active: u64,
        queued: u64,
        requests: u64,
        pub(crate) completed: u64,
        failed: u64,
    }

    impl Counts {
        pub(crate) fn report(self, out: &mut Prometheus) {
            out.scalar("active", self.active);
            out.scalar("queued", self.queued);
            out.scalar("requests_total", self.requests);
            out.scalar("completed_total", self.completed);
            out.scalar("failed_total", self.failed);
        }
    }

    #[derive(Default)]
    pub(crate) struct Activity(Mutex<Counts>);

    impl Activity {
        pub(crate) fn accept(self: &Arc<Self>) -> Request {
            let mut counts = self.0.lock().unwrap();
            counts.requests += 1;
            counts.queued += 1;
            Request {
                activity: self.clone(),
                active: false,
                success: false,
            }
        }

        pub(crate) fn snapshot(&self) -> Counts {
            *self.0.lock().unwrap()
        }
    }

    // The worker owns this through cancellation and device drain. Dropping a
    // queued request or exiting the worker releases its gauge just like a reply.
    pub(crate) struct Request {
        activity: Arc<Activity>,
        active: bool,
        success: bool,
    }

    impl Request {
        pub(crate) fn start(&mut self) {
            let mut counts = self.activity.0.lock().unwrap();
            counts.queued -= 1;
            counts.active += 1;
            self.active = true;
        }

        pub(crate) fn finish(mut self, success: bool) {
            self.success = success;
        }
    }

    impl Drop for Request {
        fn drop(&mut self) {
            let mut counts = self.activity.0.lock().unwrap();
            if self.active {
                counts.active -= 1;
            } else {
                counts.queued -= 1;
            }
            if self.success {
                counts.completed += 1;
            } else {
                counts.failed += 1;
            }
        }
    }
}
