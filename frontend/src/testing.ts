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

// The `messages` each call to the stubbed fetch sent, in order.
export function sentBodies(fetch: Mock): unknown[] {
  return fetch.mock.calls.map(([, init]) => JSON.parse(init.body).messages)
}
