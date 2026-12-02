import { mount } from '@vue/test-utils'
import { expect, test } from 'vitest'
import { strings } from '../strings'
import ChatInput from './ChatInput.vue'

const words = (n: number) => Array(n).fill('swing').join(' ')

test('Enter sends and clears; Shift+Enter does not send', async () => {
  const w = mount(ChatInput)
  const box = w.get('textarea')
  await box.setValue('Who was Bird?')
  await box.trigger('keydown', { key: 'Enter', shiftKey: true })
  expect(w.emitted('send')).toBeUndefined()
  await box.trigger('keydown', { key: 'Enter' })
  expect(w.emitted('send')).toEqual([['Who was Bird?']])
  expect(box.element.value).toBe('')
})

test('the arrow button sends', async () => {
  // Attached: a click on a submit button submits its form only inside a document.
  const w = mount(ChatInput, { attachTo: document.body })
  await w.get('textarea').setValue('Kind of Blue?')
  await w.get(`button[aria-label="${strings.input.send}"]`).trigger('click')
  expect(w.emitted('send')).toEqual([['Kind of Blue?']])
  w.unmount()
})

test('Enter during an IME composition does not send', async () => {
  const w = mount(ChatInput)
  await w.get('textarea').setValue('jazu')
  await w.get('textarea').trigger('keydown', { key: 'Enter', isComposing: true })
  expect(w.emitted('send')).toBeUndefined()
})

test('a blank message is not sent', async () => {
  const w = mount(ChatInput)
  await w.get('textarea').setValue('  \n ')
  await w.get('textarea').trigger('keydown', { key: 'Enter' })
  expect(w.emitted('send')).toBeUndefined()
})

test('disabled: Enter emits nothing and the text stays', async () => {
  const w = mount(ChatInput, { props: { disabled: true } })
  const box = w.get('textarea')
  await box.setValue('Next question')
  await box.trigger('keydown', { key: 'Enter' })
  expect(w.emitted('send')).toBeUndefined()
  expect(box.element.value).toBe('Next question')
  // Typing stays possible while a reply is pending.
  expect(box.attributes('disabled')).toBeUndefined()
  expect(w.get('button[type="submit"]').attributes('disabled')).toBeDefined()
})

test('locked: the text area itself is disabled', () => {
  const w = mount(ChatInput, { props: { disabled: true, locked: true } })
  expect(w.get('textarea').attributes('disabled')).toBeDefined()
})

test('user cap: 100 words pass, 101 do not, and the text stays', async () => {
  const w = mount(ChatInput)
  const box = w.get('textarea')
  await box.setValue(words(100))
  expect(w.get('[aria-live="polite"]').text()).toBe('')
  expect(w.get('button[type="submit"]').attributes('disabled')).toBeUndefined()
  await box.setValue(words(101))
  expect(box.element.value).toBe(words(101)) // never truncated
  expect(w.get('[aria-live="polite"]').text()).toContain(strings.input.tooLong)
  expect(w.text()).toContain(strings.input.wordCount(101))
  expect(w.get('button[type="submit"]').attributes('disabled')).toBeDefined()
  await box.trigger('keydown', { key: 'Enter' })
  expect(w.emitted('send')).toBeUndefined()
})

test('user cap: 1000 characters pass, one word of 1001 does not, and the text stays', async () => {
  const w = mount(ChatInput)
  const box = w.get('textarea')
  await box.setValue('x'.repeat(1000))
  expect(w.get('[aria-live="polite"]').text()).toBe('')
  await box.trigger('keydown', { key: 'Enter' })
  expect(w.emitted('send')).toEqual([['x'.repeat(1000)]])
  const word = 'x'.repeat(1001)
  await box.setValue(word)
  expect(w.text()).toContain(strings.input.wordCount(1))
  expect(w.get('[aria-live="polite"]').text()).toContain(strings.input.tooManyChars)
  expect(w.get('button[type="submit"]').attributes('disabled')).toBeDefined()
  await box.trigger('keydown', { key: 'Enter' })
  expect(w.emitted('send')).toHaveLength(1) // still only the 1000-character one
  expect(box.element.value).toBe(word) // never truncated
})

test('over both caps: only the character error shows', async () => {
  const w = mount(ChatInput)
  await w.get('textarea').setValue(Array(101).fill('x'.repeat(10)).join(' '))
  const status = w.get('[aria-live="polite"]').text()
  expect(status).toContain(strings.input.tooManyChars)
  expect(status).not.toContain(strings.input.tooLong)
})

test('the text area has a label', () => {
  const w = mount(ChatInput)
  const id = w.get('textarea').attributes('id')
  expect(w.get(`label[for="${id}"]`).text()).toBe(strings.input.label)
})
