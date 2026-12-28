<script setup lang="ts">
import { onMounted, useTemplateRef, watch } from 'vue'
import type { UiMessage } from '../stores/chat'
import MarkdownText from './MarkdownText.vue'
import { strings } from '../strings'

const props = defineProps<{
  messages: UiMessage[]
  pending: boolean
  canRetry: boolean
}>()
defineEmits<{ retry: []; startOver: [] }>()

const scroller = useTemplateRef('scroller')

// Follow the latest item. No streaming here: the list only grows by whole
// messages or the waiting indicator, so watching those is enough.
function toBottom() {
  const el = scroller.value
  if (el) el.scrollTop = el.scrollHeight
}
watch(() => [props.messages.length, props.pending], toBottom, { flush: 'post' })
onMounted(toBottom)
</script>

<template>
  <div ref="scroller" class="overflow-y-auto">
    <ol
      aria-live="polite"
      :aria-label="strings.chat.messages"
      class="mx-auto flex max-w-3xl flex-col gap-3 px-4 py-4"
    >
      <li
        v-for="(message, i) in messages"
        :key="message.id"
        class="flex flex-col gap-1"
        :class="message.role === 'user' ? 'items-end' : 'items-start'"
      >
        <!-- A reply is Markdown; the user's text and errors stay plain (interpolation
             escapes it, pre-wrap keeps its line breaks). -->
        <MarkdownText
          v-if="message.role === 'assistant' && message.status !== 'error'"
          :text="message.content"
          class="max-w-[85%] rounded-2xl bg-gray-100 px-4 py-2 break-words text-gray-900"
        />
        <p
          v-else
          class="max-w-[85%] rounded-2xl px-4 py-2 break-words whitespace-pre-wrap"
          :class="
            message.status === 'error' ? 'bg-gray-200 text-gray-700' : 'bg-blue-700 text-white'
          "
        >
          {{ message.content }}
        </p>
        <div
          v-if="message.status === 'error' && message.error"
          class="flex flex-wrap items-center justify-end gap-2"
        >
          <p class="flex items-center gap-1 text-sm text-red-700">
            <svg
              aria-hidden="true"
              viewBox="0 0 24 24"
              class="size-4 shrink-0"
              fill="none"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
            >
              <circle cx="12" cy="12" r="9" />
              <path d="M12 7v6M12 16.5v.5" />
            </svg>
            <span>{{ strings.errors[message.error] }}</span>
          </p>
          <button
            v-if="canRetry && i === messages.length - 1"
            type="button"
            class="min-h-11 rounded-full border border-gray-300 bg-white px-4 text-sm font-medium text-gray-900 hover:bg-gray-100 focus-visible:ring-2 focus-visible:ring-blue-700 focus-visible:outline-none"
            @click="$emit('retry')"
          >
            {{ strings.chat.retry }}
          </button>
          <button
            v-if="message.error === 'full' && !pending && i === messages.length - 1"
            type="button"
            class="min-h-11 rounded-full border border-gray-300 bg-white px-4 text-sm font-medium text-gray-900 hover:bg-gray-100 focus-visible:ring-2 focus-visible:ring-blue-700 focus-visible:outline-none"
            @click="$emit('startOver')"
          >
            {{ strings.chat.startOver }}
          </button>
        </div>
      </li>
      <li v-if="pending" class="flex gap-1 self-start rounded-2xl bg-gray-100 px-4 py-3">
        <span class="sr-only">{{ strings.chat.waiting }}</span>
        <span
          v-for="n in 3"
          :key="n"
          aria-hidden="true"
          class="size-2 animate-pulse rounded-full bg-gray-500"
        />
      </li>
    </ol>
  </div>
</template>
