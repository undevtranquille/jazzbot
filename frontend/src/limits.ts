// The API's caps on a question, mirrored so the client never sends a request that
// must fail with a 422. Source of truth: backend/src/jazzbot/api/chat.py.

export const MAX_WORDS = 100
// Characters per message = 10 × the word cap, as in chat.py: what a message
// costs in tokens, and the cap a single long word without spaces hits.
export const MAX_CHARS = 10 * MAX_WORDS

// Exactly the characters for which Python's str.isspace() is true, so that
// countWords matches chat.py's str.split(). JS \s differs: it lacks \x1c-\x1f and
// \x85, and adds \ufeff. Escapes only: these characters are invisible.
const PYTHON_WHITESPACE =
  /[\t\n\v\f\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/u

export function countWords(text: string): number {
  // split() leaves an empty string at each end when the text starts or ends with spaces.
  return text.split(PYTHON_WHITESPACE).filter(Boolean).length
}

// Python's len() counts code points; JS .length counts UTF-16 units (an emoji is 2).
export function countChars(text: string): number {
  return [...text].length
}

export function overCap(content: string): boolean {
  return countChars(content) > MAX_CHARS || countWords(content) > MAX_WORDS
}
