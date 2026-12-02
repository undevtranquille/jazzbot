// Test helpers for code that calls fetch: imported by tests only, never by the app.
import type { Mock } from 'vitest'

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
