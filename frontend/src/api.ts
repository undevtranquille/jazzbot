// Client for /v1/chat, /v1/conversation and their guest token. Errors are reduced to a
// kind: nothing from the response body or status code reaches the UI.

// API origin, empty in dev (Vite proxies /v1). Public in the bundle: never a secret.
// vite/client types it `any`; the annotation makes it a string.
const API_BASE: string = import.meta.env.VITE_API_BASE_URL ?? ''

// Above the backend's worst case for a toolless run: 3 × 30 s LLM attempts + backoff ≈ 92 s.
// A long 429 Retry-After can exceed it: the request then ends as unreachable.
export const CLIENT_TIMEOUT_MS = 100_000

// Short: the page waits for the GET on load and for the DELETE on exit, no LLM call.
export const SHORT_TIMEOUT_MS = 5_000

// sessionStorage: the token lives as long as the tab. Never read or checked here.
export const TOKEN_KEY = 'jazzbot-token'

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
}

export interface Conversation {
  conversationId: string
  messages: ChatMessage[]
}

// invalid: 422, the request is over a cap; unavailable: 503, the LLM is down;
// expired: 404, the server has no such conversation; full: 403, it takes no more
// questions; busy: 409, the server is still answering the previous one;
// unreachable: no response at all (network, client timeout); server: anything else.
export type ChatErrorKind =
  'invalid' | 'unavailable' | 'expired' | 'full' | 'busy' | 'unreachable' | 'server'

export class ChatError extends Error {
  readonly kind: ChatErrorKind

  constructor(kind: ChatErrorKind) {
    super(`chat request failed: ${kind}`)
    this.name = 'ChatError'
    this.kind = kind
  }
}

const KIND_BY_STATUS: Record<number, ChatErrorKind> = {
  403: 'full',
  404: 'expired',
  409: 'busy',
  422: 'invalid',
  503: 'unavailable',
}

async function call(
  method: string,
  path: string,
  token: string | null,
  signal: AbortSignal,
  body?: object,
): Promise<Response> {
  const headers: Record<string, string> = {}
  if (token) headers.Authorization = `Bearer ${token}`
  if (body) headers['Content-Type'] = 'application/json'
  try {
    return await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      body: body && JSON.stringify(body),
      signal,
    })
  } catch {
    // fetch rejects only when no response arrived: network down, or our abort.
    throw new ChatError('unreachable')
  }
}

// The timer stops only once `run` is done: it also covers reading the body.
async function withTimeout<T>(ms: number, run: (signal: AbortSignal) => Promise<T>): Promise<T> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), ms)
  try {
    return await run(controller.signal)
  } finally {
    clearTimeout(timer)
  }
}

async function requestToken(signal: AbortSignal): Promise<string> {
  const response = await call('POST', '/v1/auth/token', null, signal)
  if (response.status === 503) throw new ChatError('unavailable')
  if (!response.ok) throw new ChatError('server')
  const body: unknown = await response.json().catch(() => null)
  const token = (body as { access_token?: unknown } | null)?.access_token
  if (typeof token !== 'string' || token === '') throw new ChatError('server')
  sessionStorage.setItem(TOKEN_KEY, token)
  return token
}

// Without an id, the server starts a new conversation.
export function postChat(
  message: string,
  conversationId: string | null,
): Promise<{ conversationId: string; reply: string }> {
  return withTimeout(CLIENT_TIMEOUT_MS, async (signal) => {
    const send = async () => {
      const token = sessionStorage.getItem(TOKEN_KEY) ?? (await requestToken(signal))
      return call('POST', '/v1/chat', token, signal, { message, conversation_id: conversationId })
    }
    let response = await send()
    if (response.status === 401) {
      // Expired, or the API restarted: one retry with a new token, never more.
      sessionStorage.removeItem(TOKEN_KEY)
      response = await send()
    }
    if (!response.ok) throw new ChatError(KIND_BY_STATUS[response.status] ?? 'server')
    const body = (await response.json().catch(() => null)) as {
      conversation_id?: unknown
      reply?: unknown
    } | null
    const id = body?.conversation_id
    const reply = body?.reply
    // An empty reply (the model wrote no text) is an error, not an empty bubble.
    if (typeof id !== 'string' || typeof reply !== 'string' || reply === '') {
      throw new ChatError('server')
    }
    return { conversationId: id, reply }
  })
}

// null: no token, or the server has no conversation for it.
export async function getConversation(): Promise<Conversation | null> {
  const token = sessionStorage.getItem(TOKEN_KEY)
  if (!token) return null
  return withTimeout(SHORT_TIMEOUT_MS, async (signal) => {
    const response = await call('GET', '/v1/conversation', token, signal)
    if (response.status === 401) sessionStorage.removeItem(TOKEN_KEY)
    if (response.status === 401 || response.status === 404) return null
    if (!response.ok) throw new ChatError('server')
    const body = await response.json()
    return { conversationId: body.conversation_id, messages: body.messages }
  })
}

// Best effort: the answer is not read, since leaving goes on whatever it is.
export async function deleteConversation(): Promise<void> {
  const token = sessionStorage.getItem(TOKEN_KEY)
  if (!token) return
  await withTimeout(SHORT_TIMEOUT_MS, (signal) => call('DELETE', '/v1/conversation', token, signal))
}
