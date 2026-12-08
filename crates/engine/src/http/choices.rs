use super::Http;
use crate::{
    protocol::{Options, StopFilter},
    worker::{
        AdmissionReply, Command, Frame, LengthLimit, OutputReader, Submission, output_channel,
    },
};
use ampweave_core::{
    ampweave::vision::ImageInput,
    scheduler::{Pending, PromptTokens, RequestId},
};
use axum::http::StatusCode;
use std::{
    collections::VecDeque,
    future::{Future, poll_fn},
    pin::Pin,
    sync::{Arc, atomic::Ordering::Relaxed},
    task::{Context, Poll},
    time::Instant,
};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone)]
pub(super) struct Prompt {
    pub tokens: PromptTokens,
    pub scope: [u8; 32],
    pub options: Arc<Options>,
    pub stop: StopFilter,
    pub elastic_output: bool,
    pub length_limit: LengthLimit,
    pub images: Vec<ImageInput>,
}

impl Prompt {
    pub fn launch(
        self,
        server: &Http,
        first_id: RequestId,
        index: u32,
        received: Instant,
        prefilled: Option<oneshot::Sender<()>>,
    ) -> Result<(oneshot::Receiver<AdmissionReply>, OutputReader), StatusCode> {
        let (output, reader) = output_channel(&server.commands, 64);
        let (admitted, ack) = oneshot::channel();
        let request = Submission {
            pending: Pending {
                id: first_id + u64::from(index),
                prompt: self.tokens,
                max_output: self.options.max_output,
                scope: self.scope,
                received,
            },
            elastic_output: self.elastic_output,
            length_limit: self.length_limit,
            queued_at: Instant::now(),
            options: self.options,
            stop: self.stop,
            choice: index,
            prefilled,
            admitted,
            output,
            images: self.images,
        };
        server
            .commands
            .try_send(Command::Submit(Box::new(request)))
            .map_err(|error| match error {
                mpsc::error::TrySendError::Full(_) => StatusCode::TOO_MANY_REQUESTS,
                mpsc::error::TrySendError::Closed(_) => StatusCode::SERVICE_UNAVAILABLE,
            })?;
        server.metrics.requests.fetch_add(1, Relaxed);
        Ok((ack, reader))
    }
}

pub(super) enum Event {
    Started,
    Output(Frame),
}

pub(super) enum Feed {
    Single(OutputReader),
    Group(Box<Group>),
}

impl Feed {
    pub async fn recv(&mut self) -> Option<(u32, Event)> {
        match self {
            Self::Single(reader) => reader.recv().await.map(|frame| (0, Event::Output(frame))),
            Self::Group(group) => poll_fn(|cx| group.poll_next(cx)).await,
        }
    }
}

struct Choice {
    index: u32,
    reader: OutputReader,
    admission: Option<oneshot::Receiver<AdmissionReply>>,
}

impl Choice {
    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Event> {
        if let Some(admission) = self.admission.as_mut() {
            let result = std::task::ready!(Pin::new(admission).poll(cx));
            self.admission = None;
            return Poll::Ready(match result {
                Ok(Ok(())) => Event::Started,
                _ => Event::Output(Frame::Failure),
            });
        }
        self.reader
            .poll_recv(cx)
            .map(|item| Event::Output(item.unwrap_or(Frame::Failure)))
    }
}

pub(super) struct Group {
    server: Arc<Http>,
    first_id: RequestId,
    prompt: Prompt,
    prefilled: Option<oneshot::Receiver<()>>,
    active: VecDeque<Choice>,
    next: u32,
    width: usize,
}

impl Group {
    pub fn new(
        server: Arc<Http>,
        first_id: RequestId,
        prompt: Prompt,
        prefilled: Option<oneshot::Receiver<()>>,
        first: OutputReader,
    ) -> Self {
        let (page, counts) = server.metrics.kv_pages();
        let mut width = server.metrics.slots();
        if page != 0 {
            let page = page as usize;
            let pages = counts.into_iter().map(|(_, n)| n as usize).sum::<usize>();
            let shared = (prompt.tokens.len() - 1) / page;
            let output = if prompt.elastic_output {
                1
            } else {
                prompt.options.max_output as usize
            };
            let private = (prompt.tokens.len() + output).div_ceil(page) - shared;
            // A choice waiting on its own siblings' reservations should wait between waves.
            width = width.min((pages.saturating_sub(shared) / private).max(1));
        }
        Self {
            server,
            first_id,
            prompt,
            prefilled,
            active: VecDeque::from([Choice {
                index: 0,
                reader: first,
                admission: None,
            }]),
            next: 1,
            width,
        }
    }

    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<(u32, Event)>> {
        let count = self.prompt.options.choices.get();
        if let Some(prefilled) = self.prefilled.as_mut()
            && let Poll::Ready(result) = Pin::new(prefilled).poll(cx)
        {
            self.prefilled = None;
            if result.is_err() {
                // Let the first reader deliver the actual failure. Do not start more work.
                self.next = count;
            }
        }
        if self.prefilled.is_none() {
            while self.next < count && self.active.len() < self.width {
                let index = self.next;
                self.next += 1;
                let Ok((ack, reader)) = self.prompt.clone().launch(
                    &self.server,
                    self.first_id,
                    index,
                    Instant::now(),
                    None,
                ) else {
                    return Poll::Ready(Some((index, Event::Output(Frame::Failure))));
                };
                self.active.push_back(Choice {
                    index,
                    reader,
                    admission: Some(ack),
                });
            }
        }
        for _ in 0..self.active.len() {
            let mut choice = self.active.pop_front().expect("active choice exists");
            match choice.poll(cx) {
                Poll::Pending => self.active.push_back(choice),
                Poll::Ready(item) => {
                    let index = choice.index;
                    if !matches!(&item, Event::Output(Frame::Done(_) | Frame::Failure)) {
                        self.active.push_back(choice);
                    }
                    return Poll::Ready(Some((index, item)));
                }
            }
        }
        if self.active.is_empty() && self.next == count {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    }
}
