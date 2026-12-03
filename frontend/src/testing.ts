// Test helpers for code that calls fetch: imported by tests only, never by the app.
import type { Mock } from 'vitest'
import { TOKEN_KEY } from './api'

// As if the page had already asked for a token: the next fetch is the chat itself.
export function storeToken(): void {
  sessionStorage.setItem(TOKEN_KEY, 'old-token')
}

export function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

// What POST /v1/chat answers on success.
export const chatReply = (reply: string) => jsonResponse(200, { conversation_id: 'c-1', reply })

export const status = (code: number) => jsonResponse(code, { detail: 'detail of the API' })

// [method, URL] of each call to the stubbed fetch, in order.
export function calls(fetch: Mock): [string, string][] {
  return fetch.mock.calls.map(([url, init]) => [init.method, url])
}

// The body each chat call sent, in order.
export function sentBodies(fetch: Mock): unknown[] {
  return fetch.mock.calls
    .filter(([url]) => url === '/v1/chat')
    .map(([, init]) => JSON.parse(init.body))
}
