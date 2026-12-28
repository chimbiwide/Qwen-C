mod parser;
mod stream;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub use parser::parse_tool_call_inner;
pub use stream::StreamingToolCallParser;

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallDelta {
    /// Emitted once as soon as `<function=NAME>` is complete.
    /// Caller emits initial SSE chunk: index, id, type="function", function={name, arguments:""}.
    Start {
        index: usize,
        id: String,
        name: String,
    },
    /// Emitted incrementally as valid JSON argument fragments become ready.
    /// Caller emits SSE chunk: index, function={arguments}.
    Arguments {
        index: usize,
        arguments: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinishedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    /// Exact validated final JSON arguments string (matches concatenation of all emitted
    /// `ToolCallDelta::Arguments` chunks, including `final_deltas`).
    pub arguments_json: String,
    /// Final closing (`"}`, `}`, `{}`) or fallback (`Start` + `Arguments`) deltas to send on SSE.
    pub final_deltas: Vec<ToolCallDelta>,
}
