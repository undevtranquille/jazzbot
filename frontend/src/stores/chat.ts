// The conversation, in memory only: nothing is persisted, closing the page loses it.
// The current view is derived from it (App.vue): no messages = the landing.

import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { ChatError, postChat, type ChatErrorKind, type ChatMessage } from '../api'
import { MAX_MESSAGES, overCap, type Role } from '../limits'

// sent: part of the history the API sees; pending: its request is in flight;
// error: its request failed, so it is shown but never sent again unless retried.
// Only a user message is ever pending or in error.
export interface UiMessage {
  id: number // a stable v-for key
  role: Role
  content: string
  status: 'sent' | 'pending' | 'error'
  error?: ChatErrorKind
}

// 'messages': one more question would exceed the API's 10 messages.
// 'reply': the last reply is over the assistant cap, so any next request is a 422.
export type Limit = 'messages' | 'reply' | null

export const useChatStore = defineStore('chat', () => {
  const messages = ref<UiMessage[]>([])
  const pending = ref(false)
  let nextId = 0
  // Bumped by reset(): an answer to a request from before the reset is dropped.
  let generation = 0

  const sent = computed(() => messages.value.filter((m) => m.status === 'sent'))

  const limit = computed<Limit>(() => {
    const last = sent.value.at(-1)
    if (last?.role === 'assistant' && overCap(last.content, 'assistant')) return 'reply'
    // The next request would carry the sent history plus one question.
    return sent.value.length + 1 > MAX_MESSAGES ? 'messages' : null
  })

  const canSend = computed(() => !pending.value && limit.value === null)

  // Only the last message, and not after a 422: the same request would fail again.
  const canRetry = computed(() => {
    const last = messages.value.at(-1)
    return !pending.value && last?.status === 'error' && last.error !== 'invalid'
  })

  async function request(message: UiMessage): Promise<void> {
    message.status = 'pending'
    message.error = undefined
    pending.value = true
    const history: ChatMessage[] = messages.value
      .filter((m) => m.status === 'sent' || m === message)
      .map(({ role, content }) => ({ role, content }))
    const current = generation
    try {
      const reply = await postChat(history)
      if (current !== generation) return
      message.status = 'sent'
      messages.value.push({ id: nextId++, role: 'assistant', content: reply, status: 'sent' })
    } catch (error) {
      if (current !== generation) return
      message.status = 'error'
      message.error = error instanceof ChatError ? error.kind : 'server'
    } finally {
      if (current === generation) pending.value = false
    }
  }

  async function send(text: string): Promise<void> {
    const content = text.trim()
    if (!canSend.value || !content || overCap(content, 'user')) return
    messages.value.push({ id: nextId++, role: 'user', content, status: 'pending' })
    // Through the reactive array, so that the status changes reach the UI.
    await request(messages.value.at(-1)!)
  }

  async function retry(): Promise<void> {
    if (canRetry.value) await request(messages.value.at(-1)!)
  }

  function reset(): void {
    generation++
    messages.value = []
    pending.value = false
  }

  return { messages, pending, limit, canSend, canRetry, send, retry, reset }
})
