// Every text of the interface, in English (lang="en" in index.html).

import type { ChatErrorKind } from './api'
import { MAX_CHARS, MAX_WORDS } from './limits'

const expired = 'Conversation expired.'

export const strings = {
  input: {
    label: 'Your message',
    placeholder: 'Ask a question about jazz',
    send: 'Send',
    tooLong: 'This message is too long for the demo. Shorten it to send it.',
    tooManyChars: `Too long: ${MAX_CHARS.toLocaleString('en-US')} characters max.`,
    wordCount: (n: number) => `${n} / ${MAX_WORDS} words`,
  },
  landing: {
    title: 'JazzBot',
    expired,
    tagline: 'Your jazz teacher: ask about theory, harmony, standards, history or how to practise.',
    // Must stay true: dev logs message texts (log_content), and the server keeps the
    // conversation in memory until it expires, is closed or is replaced.
    dataNote:
      "Your conversation is kept in our server's memory only. It's erased when you close it here, or some time after your last activity; closing this page alone doesn't erase it right away. Your messages are sent to a third-party AI model provider to generate replies, and this demo's server logs may record them. Please don't share personal information.",
  },
  chat: {
    close: 'Close conversation',
    messages: 'Conversation',
    waiting: 'JazzBot is answering',
    retry: 'Retry',
    startOver: 'New conversation',
  },
  // Shown in the chat under the message that failed: never a status code or a detail.
  errors: {
    invalid: "This message couldn't be sent: it's over the demo's limits.",
    full: 'Limit reached.',
    expired,
    busy: 'Reply in progress. Try again in a moment.',
    unavailable: 'JazzBot is unavailable right now. Try again in a moment.',
    unreachable: "Can't reach JazzBot. Check your connection and try again.",
    server: 'Something went wrong on our side. Try again.',
    // One text per error kind: a new kind fails vue-tsc until it has its text.
  } satisfies Record<ChatErrorKind, string>,
  quit: {
    title: 'Close this conversation?',
    body: "Once closed, it's erased and can't be recovered.",
    yes: 'Yes',
    cancel: 'Cancel',
  },
}
