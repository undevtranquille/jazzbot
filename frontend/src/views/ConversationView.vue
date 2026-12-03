<script setup lang="ts">
import { storeToRefs } from 'pinia'
import { onBeforeUnmount, onMounted, useId, useTemplateRef } from 'vue'
import ChatInput from '../components/ChatInput.vue'
import MessageList from '../components/MessageList.vue'
import { useChatStore } from '../stores/chat'
import { strings } from '../strings'

const chat = useChatStore()
const { messages, pending, draft, canSend, canRetry } = storeToRefs(chat)
const dialog = useTemplateRef('dialog')
const titleId = useId()

// A native modal <dialog>: focus stays inside, Esc closes it (= Cancel), and the
// browser gives focus back to the close button afterwards.
function quit() {
  dialog.value?.close()
  chat.leave()
}

// This view exists only while there is a conversation: the browser asks before a
// close would lose it. A reload asks too, although the server still has it.
function onBeforeUnload(event: BeforeUnloadEvent) {
  event.preventDefault()
}
onMounted(() => window.addEventListener('beforeunload', onBeforeUnload))
onBeforeUnmount(() => window.removeEventListener('beforeunload', onBeforeUnload))
</script>

<template>
  <div class="flex h-dvh flex-col bg-gray-50">
    <header class="flex items-center gap-2 border-b border-gray-200 bg-white px-2 py-1">
      <button
        type="button"
        :aria-label="strings.chat.close"
        class="flex size-11 items-center justify-center rounded-full text-gray-700 hover:bg-gray-100 focus-visible:ring-2 focus-visible:ring-blue-700 focus-visible:outline-none"
        @click="dialog?.showModal()"
      >
        <svg
          aria-hidden="true"
          viewBox="0 0 24 24"
          class="size-6"
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
        >
          <path d="M6 6l12 12M18 6L6 18" />
        </svg>
      </button>
      <span class="font-semibold text-gray-900">{{ strings.landing.title }}</span>
    </header>
    <MessageList
      class="min-h-0 flex-1"
      :messages="messages"
      :pending="pending"
      :can-retry="canRetry"
      @retry="chat.retry"
      @start-over="chat.startOver"
    />
    <div class="mx-auto w-full max-w-3xl px-3 pt-2 pb-[max(env(safe-area-inset-bottom),0.5rem)]">
      <ChatInput v-model="draft" :disabled="!canSend" @send="chat.send" />
    </div>
    <dialog
      ref="dialog"
      :aria-labelledby="titleId"
      class="m-auto max-w-sm rounded-2xl bg-white p-6 text-gray-900 shadow-xl backdrop:bg-black/50"
    >
      <h2 :id="titleId" class="text-lg font-semibold">{{ strings.quit.title }}</h2>
      <p class="mt-2 text-gray-700">{{ strings.quit.body }}</p>
      <div class="mt-6 flex justify-end gap-2">
        <!-- autofocus: the safe choice gets the focus when the dialog opens. -->
        <button
          type="button"
          autofocus
          class="min-h-11 rounded-full border border-gray-300 px-5 font-medium hover:bg-gray-100 focus-visible:ring-2 focus-visible:ring-blue-700 focus-visible:outline-none"
          @click="dialog?.close()"
        >
          {{ strings.quit.cancel }}
        </button>
        <button
          type="button"
          class="min-h-11 rounded-full bg-red-700 px-5 font-medium text-white hover:bg-red-800 focus-visible:ring-2 focus-visible:ring-blue-700 focus-visible:ring-offset-2 focus-visible:outline-none"
          @click="quit"
        >
          {{ strings.quit.yes }}
        </button>
      </div>
    </dialog>
  </div>
</template>
