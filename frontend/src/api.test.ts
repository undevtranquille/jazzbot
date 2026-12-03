import { afterEach, beforeEach, expect, test, vi, type Mock } from 'vitest'
import {
  ChatError,
  CLIENT_TIMEOUT_MS,
  deleteConversation,
  getConversation,
  postChat,
  SHORT_TIMEOUT_MS,
  TOKEN_KEY,
} from './api'
import { calls, chatReply, jsonResponse, sentBodies, status, storeToken } from './testing'

beforeEach(storeToken)
afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const ask = () => postChat('Who was Monk?', 'c-1')
const askBody = { message: 'Who was Monk?', conversation_id: 'c-1' }

test('200 gives the id and the reply, and posts only the message and the id', async () => {
  const fetch = vi.fn().mockResolvedValue(chatReply('A pianist.'))
  vi.stubGlobal('fetch', fetch)
  expect(await ask()).toEqual({ conversationId: 'c-1', reply: 'A pianist.' })
  expect(calls(fetch)).toEqual([['POST', '/v1/chat']])
  expect(sentBodies(fetch)).toEqual([askBody])
})

test.each([
  [422, { detail: [{ msg: 'more than 100 words', input: 'secret' }] }, 'invalid'],
  [503, { detail: 'LLM unavailable' }, 'unavailable'],
  [500, { detail: 'Traceback (most recent call last)' }, 'server'],
  [403, { detail: 'Message limit reached' }, 'full'],
  [404, { detail: 'Conversation not found' }, 'expired'],
  [409, { detail: 'Reply in progress' }, 'busy'],
  [200, { nope: 1 }, 'server'],
  [200, { conversation_id: 'c-1', reply: 42 }, 'server'],
  [200, { conversation_id: 'c-1', reply: '' }, 'server'],
  [200, { reply: 'A pianist.' }, 'server'],
])('%i %j gives a typed error without detail', async (status, body, kind) => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(status, body)))
  const error = await ask().catch((e: unknown) => e)
  expect(error).toBeInstanceOf(ChatError)
  expect((error as ChatError).kind).toBe(kind)
  // The message names the kind only: no status code, no detail from the body.
  expect((error as ChatError).message).not.toMatch(
    /words|secret|LLM|Traceback|limit|found|progress|\d{3}/,
  )
})

test('a body that is not JSON is a server error', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('<html>', { status: 200 })))
  await expect(ask()).rejects.toMatchObject({ kind: 'server' })
})

test('a network failure is unreachable', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
  await expect(ask()).rejects.toMatchObject({ kind: 'unreachable' })
})

test.each([
  ['chat', ask, CLIENT_TIMEOUT_MS],
  // Short: the page waits for them.
  ['load', getConversation, SHORT_TIMEOUT_MS],
  ['delete', deleteConversation, SHORT_TIMEOUT_MS],
])('%s: the client timeout aborts the request and is unreachable', async (_, call, ms) => {
  vi.useFakeTimers()
  const fetch = vi.fn(
    (_url: string, init: RequestInit) =>
      new Promise<Response>((_, reject) => {
        init.signal!.addEventListener('abort', () => reject(init.signal!.reason))
      }),
  )
  vi.stubGlobal('fetch', fetch)
  const result = call().catch((e: unknown) => e)
  await vi.advanceTimersByTimeAsync(ms - 1)
  expect(fetch.mock.calls[0]![1].signal!.aborted).toBe(false)
  await vi.advanceTimersByTimeAsync(1)
  expect(await result).toMatchObject({ kind: 'unreachable' })
})

const ok = () => chatReply('A pianist.')
const denied = () => status(401)
const token = (value: string) =>
  jsonResponse(200, { access_token: value, token_type: 'bearer', expires_in: 3600 })

// The URL and the Authorization header of each call, in order.
const sent = (fetch: Mock) =>
  fetch.mock.calls.map(([url, init]) => [url, new Headers(init.headers).get('Authorization')])

test('the stored token is sent in the header, without asking for another', async () => {
  const fetch = vi.fn().mockResolvedValueOnce(ok())
  vi.stubGlobal('fetch', fetch)
  await ask()
  expect(sent(fetch)).toEqual([['/v1/chat', 'Bearer old-token']])
})

test('without a token, the first message asks for one, then stores and sends it', async () => {
  sessionStorage.clear()
  const fetch = vi.fn().mockResolvedValueOnce(token('new-token')).mockResolvedValueOnce(ok())
  vi.stubGlobal('fetch', fetch)
  expect(await ask()).toEqual({ conversationId: 'c-1', reply: 'A pianist.' })
  expect(sent(fetch)).toEqual([
    ['/v1/auth/token', null],
    ['/v1/chat', 'Bearer new-token'],
  ])
  expect(sessionStorage.getItem(TOKEN_KEY)).toBe('new-token')
})

test('a 401 replaces the token and retries with the new one', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(denied())
    .mockResolvedValueOnce(token('new-token'))
    .mockResolvedValueOnce(ok())
  vi.stubGlobal('fetch', fetch)
  expect(await ask()).toEqual({ conversationId: 'c-1', reply: 'A pianist.' })
  expect(sent(fetch)).toEqual([
    ['/v1/chat', 'Bearer old-token'],
    ['/v1/auth/token', null],
    ['/v1/chat', 'Bearer new-token'],
  ])
  expect(sentBodies(fetch)).toEqual([askBody, askBody])
  expect(sessionStorage.getItem(TOKEN_KEY)).toBe('new-token')
})

test('a second 401 is a server error: no third try', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(denied())
    .mockResolvedValueOnce(token('new-token'))
    .mockResolvedValueOnce(denied())
  vi.stubGlobal('fetch', fetch)
  await expect(ask()).rejects.toMatchObject({ kind: 'server' })
  expect(fetch).toHaveBeenCalledTimes(3)
})

const stored = { conversation_id: 'c-1', messages: [{ role: 'user', content: 'Q1' }] }

test('getConversation reads the id and the messages, with the stored token', async () => {
  const fetch = vi.fn().mockResolvedValue(jsonResponse(200, stored))
  vi.stubGlobal('fetch', fetch)
  expect(await getConversation()).toEqual({ conversationId: 'c-1', messages: stored.messages })
  expect(calls(fetch)).toEqual([['GET', '/v1/conversation']])
  expect(sent(fetch)).toEqual([['/v1/conversation', 'Bearer old-token']])
})

// One call each: no new token is asked for.
test.each([
  [401, null], // the token is of no use any more
  [404, 'old-token'],
])('getConversation: %i is no conversation, then the token is %j', async (code, kept) => {
  const fetch = vi.fn().mockResolvedValue(status(code))
  vi.stubGlobal('fetch', fetch)
  expect(await getConversation()).toBeNull()
  expect(fetch).toHaveBeenCalledTimes(1)
  expect(sessionStorage.getItem(TOKEN_KEY)).toBe(kept)
})

test('deleteConversation sends a DELETE with the stored token', async () => {
  const fetch = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
  vi.stubGlobal('fetch', fetch)
  await deleteConversation()
  expect(calls(fetch)).toEqual([['DELETE', '/v1/conversation']])
  expect(sent(fetch)).toEqual([['/v1/conversation', 'Bearer old-token']])
})

test.each([
  ['getConversation', getConversation],
  ['deleteConversation', deleteConversation],
])('without a token, %s calls nothing', async (_, call) => {
  sessionStorage.clear()
  const fetch = vi.fn()
  vi.stubGlobal('fetch', fetch)
  await call()
  expect(fetch).not.toHaveBeenCalled()
})
