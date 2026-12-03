import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia } from 'pinia'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import pkg from '../package.json'
import App from './App.vue'
import { useChatStore } from './stores/chat'
import { strings } from './strings'
import { jsonResponse, storeToken } from './testing'

let wrapper: VueWrapper | undefined

beforeEach(storeToken)
afterEach(() => {
  wrapper?.unmount()
  wrapper = undefined
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
})

// Attached: <dialog>.showModal() and focus need a document.
function mountApp() {
  wrapper = mount(App, { global: { plugins: [createPinia()] }, attachTo: document.body })
  return wrapper
}

async function ask(w: VueWrapper, text: string) {
  await w.get('textarea').setValue(text)
  await w.get('textarea').trigger('keydown', { key: 'Enter' })
  await flushPromises()
}

const closeButton = (w: VueWrapper) => w.get(`button[aria-label="${strings.chat.close}"]`)
const dialogButton = (w: VueWrapper, label: string) =>
  w
    .get('dialog')
    .findAll('button')
    .find((b) => b.text() === label)!

test('the landing shows the title, the data note and a focused input', () => {
  const w = mountApp()
  expect(w.get('h1').text()).toBe(strings.landing.title)
  expect(w.text()).toContain(strings.landing.dataNote)
  expect(document.activeElement).toBe(w.get('textarea').element)
})

test('the landing footer shows the version from package.json and the commit', () => {
  vi.stubEnv('VITE_GIT_SHA', '0123456789ab')
  expect(mountApp().get('footer').text()).toBe(`v${pkg.version} · 0123456789ab`)
})

test('without a commit at build time, the footer says unknown', () => {
  vi.stubEnv('VITE_GIT_SHA', '')
  expect(mountApp().get('footer').text()).toBe(`v${pkg.version} · unknown`)
})

test('a send opens the conversation: question, waiting indicator, then the reply', async () => {
  let resolve!: (response: Response) => void
  vi.stubGlobal(
    'fetch',
    vi.fn(() => new Promise<Response>((r) => (resolve = r))),
  )
  const w = mountApp()
  await ask(w, 'Who was Monk?')
  expect(w.find('h1').exists()).toBe(false)
  expect(w.text()).toContain('Who was Monk?')
  expect(w.text()).toContain(strings.chat.waiting)
  expect(w.get('[aria-live="polite"][aria-label]').attributes('aria-label')).toBe(
    strings.chat.messages,
  )
  resolve(jsonResponse(200, { reply: 'A pianist.' }))
  await flushPromises()
  expect(w.text()).toContain('A pianist.')
  expect(w.text()).not.toContain(strings.chat.waiting)
})

test('an error shows in the chat, without detail, and Retry resends', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(jsonResponse(503, { detail: 'LLM unavailable' }))
    .mockResolvedValueOnce(jsonResponse(200, { reply: 'A pianist.' }))
  vi.stubGlobal('fetch', fetch)
  const w = mountApp()
  await ask(w, 'Who was Monk?')
  expect(w.text()).toContain(strings.errors.unavailable)
  expect(w.text()).not.toMatch(/503|LLM unavailable/)
  await w
    .findAll('button')
    .find((b) => b.text() === strings.chat.retry)!
    .trigger('click')
  await flushPromises()
  expect(w.text()).toContain('A pianist.')
  expect(w.text()).not.toContain(strings.errors.unavailable)
})

test('at the limit: the message shows and the input is disabled', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => jsonResponse(200, { reply: 'R' })),
  )
  const w = mountApp()
  for (const q of ['1', '2', '3', '4', '5']) await ask(w, q)
  expect(w.text()).toContain(strings.chat.limit)
  expect(w.get('textarea').attributes('disabled')).toBeDefined()
})

test('quit: Cancel keeps the conversation, Yes goes back to an empty landing', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => jsonResponse(200, { reply: 'A pianist.' })),
  )
  const w = mountApp()
  await ask(w, 'Who was Monk?')

  await closeButton(w).trigger('click')
  const dialog = w.get('dialog').element as HTMLDialogElement
  expect(dialog.open).toBe(true)
  expect(w.get('dialog').text()).toContain(strings.quit.body)
  await dialogButton(w, strings.quit.cancel).trigger('click')
  expect(dialog.open).toBe(false)
  expect(useChatStore().messages).toHaveLength(2)

  await closeButton(w).trigger('click')
  await dialogButton(w, strings.quit.yes).trigger('click')
  expect(useChatStore().messages).toEqual([])
  expect(w.get('h1').text()).toBe(strings.landing.title)
})

test('leaving the page asks for confirmation only during a conversation', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => jsonResponse(200, { reply: 'A pianist.' })),
  )
  const leave = () => {
    const event = new Event('beforeunload', { cancelable: true })
    window.dispatchEvent(event)
    return event.defaultPrevented
  }
  const w = mountApp()
  expect(leave()).toBe(false)
  await ask(w, 'Who was Monk?')
  expect(leave()).toBe(true)
})
