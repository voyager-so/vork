use anyhow::{Context, Result};
use std::{sync::mpsc, thread};

/// Owns the decoder and one speculative picture. Requests use exact display
/// ordinals, so a seek can never consume a different picture's result.
pub(crate) struct FrameWorker<T> {
    requests: Option<mpsc::Sender<usize>>,
    frames: mpsc::Receiver<Result<T>>,
    thread: Option<thread::JoinHandle<()>>,
    loss: Option<crate::failure::SessionLoss>,
}

impl<T: Clone + Send + 'static> FrameWorker<T> {
    pub(crate) fn spawn(
        name: &str,
        initial: Option<usize>,
        loss: Option<crate::failure::SessionLoss>,
        mut read: impl FnMut(usize) -> Result<T> + Send + 'static,
        exists: impl Fn(usize) -> bool + Send + 'static,
    ) -> Result<Self> {
        let (requests, input) = mpsc::channel();
        let (output, frames) = mpsc::channel();
        let thread = thread::Builder::new().name(name.into()).spawn(move || {
            let mut predicted = initial.map(|index| (index, read(index)));
            let mut last: Option<(usize, T)> = None;
            for index in input {
                if let Some((i, frame)) = &last
                    && *i == index
                {
                    if output.send(Ok(frame.clone())).is_err() {
                        break;
                    }
                    continue;
                }
                let frame = match predicted.take() {
                    Some((i, result)) if i == index => result,
                    _ => read(index),
                };
                let sequential = last
                    .as_ref()
                    .is_some_and(|(i, _)| i.checked_add(1) == Some(index));
                last = frame.as_ref().ok().map(|frame| (index, frame.clone()));
                if output.send(frame).is_err() {
                    break;
                }
                if last.is_some()
                    && sequential
                    && let Some(next) = index.checked_add(1)
                    && exists(next)
                {
                    predicted = Some((next, read(next)));
                }
            }
        })?;
        Ok(Self {
            requests: Some(requests),
            frames,
            thread: Some(thread),
            loss,
        })
    }

    pub(crate) fn frame(&mut self, index: usize) -> Result<T> {
        self.requests
            .as_ref()
            .unwrap()
            .send(index)
            .context("footage worker stopped")?;
        self.frames.recv().context("footage worker stopped")?
    }
}

impl<T> Drop for FrameWorker<T> {
    fn drop(&mut self) {
        self.requests.take();
        if !self.loss.as_ref().is_some_and(crate::failure::SessionLoss::is_lost)
            && let Some(thread) = self.thread.take()
        {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_frames_keep_their_ordinals_across_holds_and_seeks() -> Result<()> {
        let (read_log, reads) = mpsc::channel();
        let mut worker = FrameWorker::spawn(
            "test footage",
            Some(0),
            None,
            move |index| {
                read_log.send(index)?;
                anyhow::ensure!(index != 3, "damaged picture");
                Ok(index)
            },
            |index| index < 5,
        )?;

        assert_eq!(worker.frame(0)?, 0);
        assert_eq!(worker.frame(1)?, 1);
        assert_eq!(worker.frame(1)?, 1);
        assert_eq!(worker.frame(2)?, 2);
        assert_eq!(worker.frame(0)?, 0);
        assert!(worker.frame(3).is_err());
        assert_eq!(worker.frame(4)?, 4);

        drop(worker);
        assert_eq!(reads.into_iter().collect::<Vec<_>>(), [0, 1, 2, 3, 0, 3, 4]);
        Ok(())
    }
}
