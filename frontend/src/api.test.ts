import { afterEach, expect, test, vi } from 'vitest'
import { ChatError, CLIENT_TIMEOUT_MS, postChat, type ChatMessage } from './api'
import { jsonResponse } from './testing'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

const history: ChatMessage[] = [{ role: 'user', content: 'Who was Monk?' }]

test('200 gives the reply and posts the history to /v1/chat', async () => {
  const fetch = vi.fn().mockResolvedValue(jsonResponse(200, { reply: 'A pianist.' }))
  vi.stubGlobal('fetch', fetch)
  expect(await postChat(history)).toBe('A pianist.')
  const [url, init] = fetch.mock.calls[0]!
  expect(url).toBe('/v1/chat')
  expect(init.method).toBe('POST')
  expect(JSON.parse(init.body)).toEqual({ messages: history })
})

test.each([
  [422, { detail: [{ msg: 'more than 100 words', input: 'secret' }] }, 'invalid'],
  [503, { detail: 'LLM unavailable' }, 'unavailable'],
  [500, { detail: 'Traceback (most recent call last)' }, 'server'],
  [404, { detail: 'Not Found' }, 'server'],
  [200, { nope: 1 }, 'server'],
  [200, { reply: 42 }, 'server'],
  [200, { reply: '' }, 'server'],
])('%i %j gives a typed error without detail', async (status, body, kind) => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(status, body)))
  const error = await postChat(history).catch((e: unknown) => e)
  expect(error).toBeInstanceOf(ChatError)
  expect((error as ChatError).kind).toBe(kind)
  // The message names the kind only: no status code, no detail from the body.
  expect((error as ChatError).message).not.toMatch(/words|secret|LLM|Traceback|Found|\d{3}/)
})

test('a body that is not JSON is a server error', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('<html>', { status: 200 })))
  await expect(postChat(history)).rejects.toMatchObject({ kind: 'server' })
})

test('a network failure is unreachable', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
  await expect(postChat(history)).rejects.toMatchObject({ kind: 'unreachable' })
})

test('the client timeout aborts the request and is unreachable', async () => {
  vi.useFakeTimers()
  const fetch = vi.fn(
    (_url: string, init: RequestInit) =>
      new Promise<Response>((_, reject) => {
        init.signal!.addEventListener('abort', () => reject(init.signal!.reason))
      }),
  )
  vi.stubGlobal('fetch', fetch)
  const result = postChat(history).catch((e: unknown) => e)
  await vi.advanceTimersByTimeAsync(CLIENT_TIMEOUT_MS - 1)
  expect(fetch.mock.calls[0]![1].signal!.aborted).toBe(false)
  await vi.advanceTimersByTimeAsync(1)
  expect(await result).toMatchObject({ kind: 'unreachable' })
})
