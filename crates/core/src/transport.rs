//! Process-local counters for the routes used by GPU pipeline traffic.
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Route {
    Peer,
    Host,
    HostFallback,
}

impl Route {
    pub fn is_peer(self) -> bool {
        self == Self::Peer
    }
}

#[derive(Clone, Debug)]
pub struct Link {
    route: Route,
    bytes: Arc<AtomicU64>,
}

impl Link {
    pub fn route(&self) -> Route {
        self.route
    }

    /// Count one logical payload after the transfer succeeds. Host traffic is
    /// counted once even though it crosses the bus twice.
    pub fn record(&self, bytes: usize) {
        self.bytes.fetch_add(bytes as u64, Relaxed);
    }

    pub fn bytes(&self) -> u64 {
        self.bytes.load(Relaxed)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Links(BTreeMap<(usize, usize), Link>);

impl Links {
    pub fn new(routes: impl IntoIterator<Item = ((usize, usize), Route)>) -> Self {
        Self(
            routes
                .into_iter()
                .map(|(edge, route)| {
                    (
                        edge,
                        Link {
                            route,
                            bytes: Arc::new(AtomicU64::new(0)),
                        },
                    )
                })
                .collect(),
        )
    }

    pub fn get(&self, source: usize, destination: usize) -> Option<&Link> {
        self.0.get(&(source, destination))
    }

    pub fn iter(&self) -> impl Iterator<Item = ((usize, usize), &Link)> {
        self.0.iter().map(|(&edge, path)| (edge, path))
    }
}
