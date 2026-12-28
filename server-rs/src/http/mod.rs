mod handlers_admin;
mod handlers_chat;
mod handlers_completions;
mod router;
mod sampling;

#[cfg(test)]
mod tests;

use bytes::Bytes;
use std::convert::Infallible;

pub type BoxBody = http_body_util::combinators::BoxBody<Bytes, Infallible>;

pub use router::handle_request;
pub use sampling::{next_call_id, prepare_chat_input, ParsedChatInput};
