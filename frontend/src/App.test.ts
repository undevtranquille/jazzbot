import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia } from 'pinia'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import pkg from '../package.json'
import App from './App.vue'
import { useChatStore } from './stores/chat'
import { strings } from './strings'
import { calls, chatReply, jsonResponse, status, storeToken } from './testing'

let wrapper: VueWrapper | undefined

beforeEach(() => sessionStorage.clear())
afterEach(() => {
  wrapper?.unmount()
  wrapper = undefined
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
})

// Attached: <dialog>.showModal() and focus need a document.
function mountApp() {
  wrapper = mount(App, { global: { plugins: [createPinia()] }, attachTo: document.body })
  // After mounting: the page starts without a token, so it has nothing to load.
  storeToken()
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
  resolve(chatReply('A pianist.'))
  await flushPromises()
  expect(w.text()).toContain('A pianist.')
  expect(w.text()).not.toContain(strings.chat.waiting)
})

test('an error shows in the chat, without detail, and Retry resends', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(jsonResponse(503, { detail: 'LLM unavailable' }))
    .mockResolvedValueOnce(chatReply('A pianist.'))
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

test('409 shows that a reply is in progress', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(status(409)))
  const w = mountApp()
  await ask(w, 'Who was Monk?')
  expect(w.text()).toContain(strings.errors.busy)
})

test('403 shows the limit, and New conversation goes back with the text kept', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(status(403))
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
  vi.stubGlobal('fetch', fetch)
  const w = mountApp()
  await ask(w, 'Who was Monk?')
  expect(w.text()).toContain(strings.errors.full)
  await w
    .findAll('button')
    .find((b) => b.text() === strings.chat.startOver)!
    .trigger('click')
  await flushPromises()
  expect(w.get('h1').text()).toBe(strings.landing.title)
  expect(w.get('textarea').element.value).toBe('Who was Monk?')
})

test('404 goes back with "Conversation expired" and the text kept', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(status(404)))
  const w = mountApp()
  await ask(w, 'Who was Monk?')
  expect(w.get('h1').text()).toBe(strings.landing.title)
  expect(w.text()).toContain(strings.landing.expired)
  expect(w.get('textarea').element.value).toBe('Who was Monk?')
})

test('a reload shows the stored conversation', async () => {
  storeToken()
  const messages = [{ role: 'user', content: 'Who was Monk?' }]
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(jsonResponse(200, { conversation_id: 'c-1', messages })),
  )
  const w = mountApp()
  await flushPromises()
  expect(w.find('h1').exists()).toBe(false)
  expect(w.text()).toContain('Who was Monk?')
})

test('a reply shows its markdown; HTML, unsafe links and images stay text', async () => {
  storeToken()
  const reply =
    '**ii-V-I** <b>raw</b> [doc](https://docs.invalid) [bad](javascript:alert(1)) ![pic](https://docs.invalid/x.png)'
  const messages = [
    { role: 'user', content: '**as typed**' },
    { role: 'assistant', content: reply },
  ]
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(jsonResponse(200, { conversation_id: 'c-1', messages })),
  )
  const w = mountApp()
  await flushPromises()
  expect(w.text()).toContain('**as typed**')
  expect(w.get('strong').text()).toBe('ii-V-I')
  expect(w.find('b').exists()).toBe(false)
  expect(w.text()).toContain('<b>raw</b>')
  expect(w.findAll('a').map((a) => [a.attributes('href'), a.attributes('rel')])).toEqual([
    ['https://docs.invalid', 'noopener noreferrer'],
  ])
  expect(w.find('img').exists()).toBe(false)
  expect(w.text()).toContain('pic')
})

test('quit: Cancel deletes nothing, Yes deletes and goes back to the landing', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(chatReply('A pianist.'))
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
  vi.stubGlobal('fetch', fetch)
  const w = mountApp()
  await ask(w, 'Who was Monk?')

  await closeButton(w).trigger('click')
  const dialog = w.get('dialog').element as HTMLDialogElement
  expect(dialog.open).toBe(true)
  expect(w.get('dialog').text()).toContain(strings.quit.body)
  await dialogButton(w, strings.quit.cancel).trigger('click')
  expect(dialog.open).toBe(false)
  expect(useChatStore().messages).toHaveLength(2)
  expect(fetch).toHaveBeenCalledTimes(1) // the question only

  await closeButton(w).trigger('click')
  await dialogButton(w, strings.quit.yes).trigger('click')
  await flushPromises()
  expect(calls(fetch).at(-1)).toEqual(['DELETE', '/v1/conversation'])
  expect(w.get('h1').text()).toBe(strings.landing.title)
})

test('leaving the page asks for confirmation only during a conversation', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => chatReply('A pianist.')),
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
