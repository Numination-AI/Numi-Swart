use super::{context::ConversationContext, message::Message};

/// Coordinates model, memory, and tool modules once a generation backend exists.
#[derive(Default)]
pub struct Engine {
    context: ConversationContext,
}

impl Engine {
    pub fn context(&self) -> &ConversationContext {
        &self.context
    }

    pub fn add_message(&mut self, message: Message) {
        self.context.push(message);
    }
}
