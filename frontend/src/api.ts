// Client for POST /v1/chat and its guest token. Errors are reduced to a kind: nothing from the
// response body or status code reaches the UI.

import type { Role } from './limits'

// API origin, empty in dev (Vite proxies /v1). Public in the bundle: never a secret.
// vite/client types it `any`; the annotation makes it a string.
const API_BASE: string = import.meta.env.VITE_API_BASE_URL ?? ''

// Above the backend's worst case for a toolless run: 3 × 30 s LLM attempts + backoff ≈ 92 s.
// A long 429 Retry-After can exceed it: the request then ends as unreachable.
export const CLIENT_TIMEOUT_MS = 100_000

// sessionStorage: the token lives as long as the tab. Never read or checked here.
export const TOKEN_KEY = 'jazzbot-token'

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

async function post(
  path: string,
  headers: Record<string, string>,
  body: string | undefined,
  signal: AbortSignal,
): Promise<Response> {
  try {
    return await fetch(`${API_BASE}${path}`, { method: 'POST', headers, body, signal })
  } catch {
    // fetch rejects only when no response arrived: network down, or our abort.
    throw new ChatError('unreachable')
  }
}

async function requestToken(signal: AbortSignal): Promise<string> {
  const response = await post('/v1/auth/token', {}, undefined, signal)
  if (response.status === 503) throw new ChatError('unavailable')
  if (!response.ok) throw new ChatError('server')
  const body: unknown = await response.json().catch(() => null)
  const token = (body as { access_token?: unknown } | null)?.access_token
  if (typeof token !== 'string' || token === '') throw new ChatError('server')
  sessionStorage.setItem(TOKEN_KEY, token)
  return token
}

async function sendChat(messages: ChatMessage[], signal: AbortSignal): Promise<Response> {
  const token = sessionStorage.getItem(TOKEN_KEY) ?? (await requestToken(signal))
  const headers = { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }
  return post('/v1/chat', headers, JSON.stringify({ messages }), signal)
}

export async function postChat(messages: ChatMessage[]): Promise<string> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), CLIENT_TIMEOUT_MS)
  try {
    let response = await sendChat(messages, controller.signal)
    if (response.status === 401) {
      // Expired, or the API restarted: one retry with a new token, never more.
      sessionStorage.removeItem(TOKEN_KEY)
      response = await sendChat(messages, controller.signal)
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
