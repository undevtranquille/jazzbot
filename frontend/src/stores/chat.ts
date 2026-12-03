// The conversation the server keeps, as shown: in memory only, read again on load.
// The current view is derived from it (App.vue): no messages = the landing.

import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  ChatError,
  deleteConversation,
  getConversation,
  postChat,
  type ChatErrorKind,
  type ChatMessage,
} from '../api'
import { overCap } from '../limits'

// sent: the server has it; pending: its request is in flight; error: its request
// failed, so it is shown but never sent again unless retried.
// Only a user message is ever pending or in error.
export interface UiMessage extends ChatMessage {
  id: number // a stable v-for key
  status: 'sent' | 'pending' | 'error'
  error?: ChatErrorKind
}

export const useChatStore = defineStore('chat', () => {
  const messages = ref<UiMessage[]>([])
  const pending = ref(false)
  // Here, not in the input: each view has its own, and the text outlives the view.
  const draft = ref('')
  const expired = ref(false)
  let conversationId: string | null = null
  let nextId = 0
  // Bumped by erase() and clear(): an answer to a request from before it is dropped.
  let generation = 0

  const canSend = computed(() => !pending.value)

  // Only the last message, and only if the same request could succeed.
  const canRetry = computed(() => {
    const last = messages.value.at(-1)
    return (
      !pending.value &&
      last?.status === 'error' &&
      last.error !== 'invalid' &&
      last.error !== 'full'
    )
  })

  function clear(): void {
    generation++
    messages.value = []
    conversationId = null
    pending.value = false
  }

  // Before whatever was typed since: neither text is lost.
  function backToDraft(text: string): void {
    draft.value = draft.value ? `${text}\n${draft.value}` : text
  }

  async function load(): Promise<void> {
    // A message sent meanwhile would replace the conversation being read.
    pending.value = true
    try {
      const stored = await getConversation()
      if (!stored) return
      messages.value = stored.messages.map((m) => ({ ...m, id: nextId++, status: 'sent' }))
      conversationId = stored.conversationId
    } catch {
      // Not readable: an empty page, and the next message starts a new conversation.
    } finally {
      pending.value = false
    }
  }

  async function request(message: UiMessage): Promise<void> {
    message.status = 'pending'
    message.error = undefined
    pending.value = true
    const current = generation
    try {
      const answer = await postChat(message.content, conversationId)
      if (current !== generation) return
      conversationId = answer.conversationId
      message.status = 'sent'
      messages.value.push({
        id: nextId++,
        role: 'assistant',
        content: answer.reply,
        status: 'sent',
      })
    } catch (error) {
      if (current !== generation) return
      const kind = error instanceof ChatError ? error.kind : 'server'
      if (kind === 'expired') {
        clear()
        expired.value = true
        backToDraft(message.content)
        return
      }
      message.status = 'error'
      message.error = kind
    } finally {
      if (current === generation) pending.value = false
    }
  }

  async function send(text: string): Promise<void> {
    const content = text.trim()
    if (!canSend.value || !content || overCap(content)) return
    expired.value = false
    messages.value.push({ id: nextId++, role: 'user', content, status: 'pending' })
    // Through the reactive array, so that the status changes reach the UI.
    await request(messages.value.at(-1)!)
  }

  async function retry(): Promise<void> {
    if (canRetry.value) await request(messages.value.at(-1)!)
  }

  async function erase(): Promise<void> {
    // At once: a late answer is dropped, and no send starts before the DELETE ends,
    // which could otherwise erase the next conversation.
    generation++
    pending.value = true
    try {
      await deleteConversation()
    } catch {
      // Leave anyway.
    }
    clear()
  }

  async function leave(): Promise<void> {
    await erase()
    draft.value = ''
  }

  // After a 403: a new conversation, with the refused question back in the input.
  async function startOver(): Promise<void> {
    const refused = messages.value.at(-1)
    await erase()
    if (refused) backToDraft(refused.content)
  }

  return {
    messages,
    pending,
    draft,
    expired,
    canSend,
    canRetry,
    load,
    send,
    retry,
    leave,
    startOver,
  }
})
