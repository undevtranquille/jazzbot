import { expect, test } from 'vitest'
import { MAX_CHARS, MAX_WORDS, countWords, overCap } from './limits'

const words = (n: number) => Array(n).fill('w').join(' ')

// Same results as Python's str.split() in backend/src/jazzbot/api/chat.py.
test.each([
  ['', 0],
  ['   ', 0],
  ['jazz', 1],
  ['  a   b  ', 2],
  ['a\nb\tc', 3],
  ['!!! ?', 2], // punctuation alone is a word
  ['a\u00a0b', 2], // no-break space: whitespace for both
  ['a\u001fb', 2], // unit separator: whitespace for Python, not for JS \s
  ['a\u0085b', 2], // next line: whitespace for Python, not for JS \s
  ['a\ufeffb', 1], // BOM: whitespace for JS \s, not for Python
])('countWords(%j) = %i', (text, n) => {
  expect(countWords(text)).toBe(n)
})

test('user cap: MAX_WORDS words pass, one more does not', () => {
  expect(overCap(words(MAX_WORDS))).toBe(false)
  expect(overCap(words(MAX_WORDS + 1))).toBe(true)
})

test('user cap: MAX_CHARS characters pass, one more does not, counted in code points', () => {
  expect(overCap('x'.repeat(MAX_CHARS))).toBe(false)
  expect(overCap('x'.repeat(MAX_CHARS + 1))).toBe(true)
  // Twice as many UTF-16 units, but MAX_CHARS code points, as Python's len() counts them.
  expect(overCap('😀'.repeat(MAX_CHARS))).toBe(false)
})
