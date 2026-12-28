import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { calls, chatReply, jsonResponse, sentBodies, status, storeToken } from '../testing'
import { MAX_WORDS } from '../limits'
import { useChatStore } from './chat'

beforeEach(() => {
  setActivePinia(createPinia())
  storeToken()
})
afterEach(() => vi.unstubAllGlobals())

const ok = chatReply
const down = () => status(503)
const body = (message: string, conversation_id: string | null) => ({ message, conversation_id })

test('each request carries only the new message and the id', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(ok('R1')).mockResolvedValueOnce(ok('R2'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  await chat.send('Q2')
  expect(sentBodies(fetch)).toEqual([body('Q1', null), body('Q2', 'c-1')])
  expect(chat.messages.map((m) => [m.role, m.content, m.status])).toEqual([
    ['user', 'Q1', 'sent'],
    ['assistant', 'R1', 'sent'],
    ['user', 'Q2', 'sent'],
    ['assistant', 'R2', 'sent'],
  ])
})

test('error then retry resends the same message', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(down()).mockResolvedValueOnce(ok('R1'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  expect(chat.messages.at(-1)).toMatchObject({ status: 'error', error: 'unavailable' })
  expect(chat.canRetry).toBe(true)
  await chat.retry()
  expect(sentBodies(fetch)[1]).toEqual(body('Q1', null))
  expect(chat.messages.map((m) => [m.content, m.status])).toEqual([
    ['Q1', 'sent'],
    ['R1', 'sent'],
  ])
})

test('a new message after an error: the failed one stays shown, no retry', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(down()).mockResolvedValueOnce(ok('R2'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  await chat.send('Q2')
  expect(chat.messages[0]).toMatchObject({ content: 'Q1', status: 'error' })
  expect(chat.canRetry).toBe(false)
})

test.each([
  [422, 'invalid', false], // the same request would fail the same way
  [403, 'full', false],
  [409, 'busy', true],
])('%i shows the message as %s, retry possible: %s', async (code, kind, canRetry) => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(status(code)))
  const chat = useChatStore()
  await chat.send('Q1')
  expect(chat.messages.at(-1)).toMatchObject({ status: 'error', error: kind })
  expect(chat.canRetry).toBe(canRetry)
})

test('one request at a time', async () => {
  let resolve!: (response: Response) => void
  const fetch = vi.fn(() => new Promise<Response>((r) => (resolve = r)))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  const first = chat.send('Q1')
  expect(chat.pending).toBe(true)
  expect(chat.messages.at(-1)).toMatchObject({ content: 'Q1', status: 'pending' })
  await chat.send('Q2')
  expect(fetch).toHaveBeenCalledTimes(1)
  resolve(ok('R1'))
  await first
  expect(chat.pending).toBe(false)
  expect(chat.messages.map((m) => m.content)).toEqual(['Q1', 'R1'])
})

test('blank or over-cap text is not sent', async () => {
  const fetch = vi.fn()
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('   ')
  await chat.send('w '.repeat(MAX_WORDS + 1))
  expect(fetch).not.toHaveBeenCalled()
  expect(chat.messages).toEqual([])
})

const stored = {
  conversation_id: 'c-1',
  messages: [
    { role: 'user', content: 'Q1' },
    { role: 'assistant', content: 'R1' },
  ],
}

test('load shows the stored conversation, and the next message continues it', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(jsonResponse(200, stored))
    .mockResolvedValueOnce(ok('R2'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  const loading = chat.load()
  expect(chat.canSend).toBe(false) // a message sent now would replace the conversation
  await loading
  expect(chat.messages.map((m) => [m.role, m.content, m.status])).toEqual([
    ['user', 'Q1', 'sent'],
    ['assistant', 'R1', 'sent'],
  ])
  await chat.send('Q2')
  expect(sentBodies(fetch)).toEqual([body('Q2', 'c-1')])
})

test.each([401, 404, 500])('load: %i gives an empty page without error', async (code) => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(status(code)))
  const chat = useChatStore()
  await chat.load()
  expect(chat.messages).toEqual([])
  expect(chat.expired).toBe(false)
  expect(chat.canSend).toBe(true)
})

test('401 then 404: the conversation is gone, the text is kept, nothing is resent', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(ok('R1'))
    .mockResolvedValueOnce(status(401))
    .mockResolvedValueOnce(jsonResponse(200, { access_token: 'new-token' }))
    .mockResolvedValueOnce(status(404))
    .mockResolvedValueOnce(ok('R2'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  const second = chat.send('Q2')
  chat.draft = 'typed meanwhile'
  await second
  expect(fetch).toHaveBeenCalledTimes(4)
  expect(chat.messages).toEqual([])
  expect(chat.expired).toBe(true)
  expect(chat.draft).toBe('Q2\ntyped meanwhile')

  await chat.send('Q2')
  expect(sentBodies(fetch).at(-1)).toEqual(body('Q2', null)) // the old id is forgotten
  expect(chat.expired).toBe(false)
})

const noContent = () => new Response(null, { status: 204 })

test('startOver after a 403 erases the conversation and keeps the text', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(ok('R10'))
    .mockResolvedValueOnce(status(403))
    .mockResolvedValueOnce(noContent())
    .mockResolvedValueOnce(ok('R1'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q10')
  await chat.send('Q11')
  await chat.startOver()
  expect(calls(fetch).at(-1)).toEqual(['DELETE', '/v1/conversation'])
  expect(chat.messages).toEqual([])
  expect(chat.draft).toBe('Q11')

  await chat.send('Q1')
  expect(sentBodies(fetch).at(-1)).toEqual(body('Q1', null))
})

test.each([
  ['succeeds', () => Promise.resolve(noContent())],
  ['is refused', () => Promise.resolve(status(500))],
  ['gets no answer', () => Promise.reject(new TypeError('Failed to fetch'))],
])('leave empties the page when the DELETE %s', async (_, answer) => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(ok('R1'))
    .mockImplementationOnce(answer)
    .mockResolvedValueOnce(ok('R2'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  chat.draft = 'unsent'
  await chat.leave()
  expect(calls(fetch).at(-1)).toEqual(['DELETE', '/v1/conversation'])
  expect(chat.messages).toEqual([])
  expect(chat.draft).toBe('')
  await chat.send('Q2')
  expect(sentBodies(fetch).at(-1)).toEqual(body('Q2', null))
})

test('leave drops an answer still in flight', async () => {
  let resolve!: (response: Response) => void
  const fetch = vi
    .fn()
    .mockImplementationOnce(() => new Promise<Response>((r) => (resolve = r)))
    .mockResolvedValueOnce(noContent())
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  const first = chat.send('Q1')
  await chat.leave()
  resolve(ok('late'))
  await first
  expect(chat.messages).toEqual([])
  expect(chat.pending).toBe(false)
})
