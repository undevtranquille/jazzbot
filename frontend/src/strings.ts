// Every text of the interface, in English (lang="en" in index.html).

import type { ChatErrorKind } from './api'
import { MAX_CHARS, MAX_WORDS } from './limits'

export const strings = {
  input: {
    label: 'Your message',
    placeholder: 'Ask a question about jazz',
    send: 'Send',
    tooLong: 'This message is too long for the demo. Shorten it to send it.',
    tooManyChars: `Too long: ${MAX_CHARS.user.toLocaleString('en-US')} characters max.`,
    wordCount: (n: number) => `${n} / ${MAX_WORDS.user} words`,
  },
  landing: {
    title: 'JazzBot',
    tagline: 'Your jazz teacher: ask about theory, harmony, standards, history or how to practise.',
    // Must stay true: dev logs message texts (log_content) and the server keeps no conversation.
    dataNote:
      "Conversations aren't saved: closing this page erases yours. Your messages are sent to a third-party AI model provider to generate replies, and this demo's server logs may record them. Please don't share personal information.",
  },
  chat: {
    close: 'Close conversation',
    messages: 'Conversation',
    waiting: 'JazzBot is answering',
    retry: 'Retry',
    limit: "You've reached this demo's limit. Thanks for trying JazzBot!",
  },
  // Shown in the chat under the message that failed: never a status code or a detail.
  errors: {
    invalid: "This message couldn't be sent: it's over the demo's limits.",
    unavailable: 'JazzBot is unavailable right now. Try again in a moment.',
    unreachable: "Can't reach JazzBot. Check your connection and try again.",
    server: 'Something went wrong on our side. Try again.',
    // One text per error kind: a new kind fails vue-tsc until it has its text.
  } satisfies Record<ChatErrorKind, string>,
  quit: {
    title: 'Close this conversation?',
    body: "It isn't saved anywhere: once closed, it's lost for good.",
    yes: 'Yes',
    cancel: 'Cancel',
  },
}
