// Client for POST /v1/chat. Errors are reduced to a kind: nothing from the
// response body or status code reaches the UI.

import type { Role } from './limits'

// API origin, empty in dev (Vite proxies /v1). Public in the bundle: never a secret.
// vite/client types it `any`; the annotation makes it a string.
const API_BASE: string = import.meta.env.VITE_API_BASE_URL ?? ''

// Above the backend's worst case for a toolless run: 3 × 30 s LLM attempts + backoff ≈ 92 s.
// A long 429 Retry-After can exceed it: the request then ends as unreachable.
export const CLIENT_TIMEOUT_MS = 100_000

export interface ChatMessage {
  role: Role
  content: string
}

// invalid: 422, the request is over a cap; unavailable: 503, the LLM is down;
// unreachable: no response at all (network, client timeout); server: anything else.
export type ChatErrorKind = 'invalid' | 'unavailable' | 'unreachable' | 'server'

export class ChatError extends Error {
  readonly kind: ChatErrorKind

  constructor(kind: ChatErrorKind) {
    super(`chat request failed: ${kind}`)
    this.name = 'ChatError'
    this.kind = kind
  }
}

export async function postChat(messages: ChatMessage[]): Promise<string> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), CLIENT_TIMEOUT_MS)
  try {
    let response: Response
    try {
      response = await fetch(`${API_BASE}/v1/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages }),
        signal: controller.signal,
      })
    } catch {
      // fetch rejects only when no response arrived: network down, or our abort.
      throw new ChatError('unreachable')
    }
    if (response.status === 422) throw new ChatError('invalid')
    if (response.status === 503) throw new ChatError('unavailable')
    if (!response.ok) throw new ChatError('server')
    const body: unknown = await response.json().catch(() => null)
    const reply = (body as { reply?: unknown } | null)?.reply
    // An empty reply (the model wrote no text) is an error, not an empty bubble.
    if (typeof reply !== 'string' || reply === '') throw new ChatError('server')
    return reply
  } finally {
    // Also covers reading the body: the timer stops only once the reply is in.
    clearTimeout(timer)
  }
}
