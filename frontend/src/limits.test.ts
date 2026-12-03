import { expect, test } from 'vitest'
import { countWords, overCap } from './limits'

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

test('user cap: 100 words pass, 101 do not', () => {
  expect(overCap(words(100))).toBe(false)
  expect(overCap(words(101))).toBe(true)
})

test('user cap: 1000 characters pass, 1001 do not, counted in code points', () => {
  expect(overCap('x'.repeat(1000))).toBe(false)
  expect(overCap('x'.repeat(1001))).toBe(true)
  // 2000 UTF-16 units, but 1000 code points, as Python's len() counts them.
  expect(overCap('😀'.repeat(1000))).toBe(false)
})
