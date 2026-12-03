import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { jsonResponse, sentBodies, storeToken } from '../testing'
import { useChatStore } from './chat'

beforeEach(() => {
  setActivePinia(createPinia())
  storeToken()
})
afterEach(() => vi.unstubAllGlobals())

const ok = (reply: string) => jsonResponse(200, { reply })
const down = () => jsonResponse(503, { detail: 'LLM unavailable' })
const user = (content: string) => ({ role: 'user', content })
const assistant = (content: string) => ({ role: 'assistant', content })

test('two turns: each request carries the exact history', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(ok('R1')).mockResolvedValueOnce(ok('R2'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  await chat.send('Q2')
  expect(sentBodies(fetch)).toEqual([[user('Q1')], [user('Q1'), assistant('R1'), user('Q2')]])
  expect(chat.messages.map((m) => [m.role, m.content, m.status])).toEqual([
    ['user', 'Q1', 'sent'],
    ['assistant', 'R1', 'sent'],
    ['user', 'Q2', 'sent'],
    ['assistant', 'R2', 'sent'],
  ])
})

test('error then retry resends the same history', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(down()).mockResolvedValueOnce(ok('R1'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  expect(chat.messages.at(-1)).toMatchObject({ status: 'error', error: 'unavailable' })
  expect(chat.canRetry).toBe(true)
  await chat.retry()
  expect(sentBodies(fetch)[1]).toEqual([user('Q1')])
  expect(chat.messages.map((m) => [m.content, m.status])).toEqual([
    ['Q1', 'sent'],
    ['R1', 'sent'],
  ])
})

test('a new message after an error: the failed one stays shown, is not sent, no retry', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(down()).mockResolvedValueOnce(ok('R2'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  await chat.send('Q1')
  await chat.send('Q2')
  expect(sentBodies(fetch)[1]).toEqual([user('Q2')])
  expect(chat.messages[0]).toMatchObject({ content: 'Q1', status: 'error' })
  expect(chat.canRetry).toBe(false)
})

test('no retry on invalid: the same request would fail the same way', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(422, { detail: [] })))
  const chat = useChatStore()
  await chat.send('Q1')
  expect(chat.messages.at(-1)).toMatchObject({ status: 'error', error: 'invalid' })
  expect(chat.canRetry).toBe(false)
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
  await chat.send(Array(101).fill('w').join(' '))
  expect(fetch).not.toHaveBeenCalled()
  expect(chat.messages).toEqual([])
})

test('the 10-message cap stops the conversation after the 5th reply', async () => {
  const fetch = vi.fn(async () => ok('R'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  for (const q of ['1', '2', '3', '4']) await chat.send(q)
  expect(chat.limit).toBeNull()
  await chat.send('5')
  expect(chat.messages).toHaveLength(10)
  expect(chat.limit).toBe('messages')
  expect(chat.canSend).toBe(false)
  await chat.send('6')
  expect(fetch).toHaveBeenCalledTimes(5)
})

test('a failed message does not count toward the 10', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(down())
    .mockImplementation(async () => ok('R'))
  vi.stubGlobal('fetch', fetch)
  const chat = useChatStore()
  for (const q of ['0', '1', '2', '3', '4', '5']) await chat.send(q)
  expect(fetch).toHaveBeenCalledTimes(6)
  expect(sentBodies(fetch).at(-1)).toHaveLength(9)
  expect(chat.messages).toHaveLength(11) // the failed one is still shown
  expect(chat.limit).toBe('messages')
})

test('a reply over the assistant cap ends the conversation', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => ok(Array(501).fill('w').join(' '))),
  )
  const chat = useChatStore()
  await chat.send('Q1')
  expect(chat.messages.at(-1)!.content.split(' ')).toHaveLength(501) // shown in full
  expect(chat.limit).toBe('reply')
  expect(chat.canSend).toBe(false)
})

test('reset empties the store and drops an answer still in flight', async () => {
  let resolve!: (response: Response) => void
  vi.stubGlobal(
    'fetch',
    vi.fn(() => new Promise<Response>((r) => (resolve = r))),
  )
  const chat = useChatStore()
  const first = chat.send('Q1')
  chat.reset()
  expect(chat.messages).toEqual([])
  expect(chat.pending).toBe(false)
  resolve(ok('late'))
  await first
  expect(chat.messages).toEqual([])
  expect(chat.pending).toBe(false)
})
