<script setup lang="ts">
import { computed, nextTick, onMounted, ref, useId, watch } from 'vue'
import { countChars, countWords, MAX_CHARS, overCap } from '../limits'
import { strings } from '../strings'

const props = defineProps<{
  // No send (pending reply, or limit): typing stays possible and the draft is kept.
  disabled?: boolean
  // The conversation is over (limit): the text area itself is disabled.
  locked?: boolean
}>()

const emit = defineEmits<{ send: [text: string] }>()

const draft = ref('')
const box = ref<HTMLTextAreaElement>()
const id = useId()
const statusId = useId()
const counterId = useId()

// Never truncated (maxlength would cut a paste silently). Same check as the store,
// so the button and send() agree.
const tooLong = computed(() => overCap(draft.value, 'user'))
// Both caps over: the character one is shown, the one that costs tokens.
const error = computed(() => {
  if (!tooLong.value) return ''
  return countChars(draft.value) > MAX_CHARS.user
    ? strings.input.tooManyChars
    : strings.input.tooLong
})
const wordCount = computed(() => strings.input.wordCount(countWords(draft.value)))
const canSubmit = computed(() => !props.disabled && !tooLong.value && draft.value.trim() !== '')

function submit() {
  if (!canSubmit.value) return
  emit('send', draft.value)
  draft.value = ''
}

function onEnter(event: KeyboardEvent) {
  // Enter that validates an IME composition (Japanese, Chinese...) is not a send.
  if (event.isComposing) return
  // Always: no newline from Enter, even when sending is off.
  event.preventDefault()
  submit()
}

// Grow with the text; max-h-40 then caps it and overflow-y-auto scrolls. JS rather
// than CSS field-sizing, which not every browser supports.
watch(draft, async () => {
  await nextTick()
  const el = box.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = `${el.scrollHeight}px`
})

// Each view mounts its own input: focus lands on it when the view appears.
onMounted(() => box.value?.focus())
</script>

<template>
  <form @submit.prevent="submit">
    <label :for="id" class="sr-only">{{ strings.input.label }}</label>
    <div
      class="flex items-end gap-2 rounded-3xl border border-gray-300 bg-white p-1.5 focus-within:ring-2 focus-within:ring-blue-700"
    >
      <textarea
        :id="id"
        ref="box"
        v-model="draft"
        rows="1"
        :placeholder="strings.input.placeholder"
        :disabled="locked"
        :aria-describedby="`${statusId} ${counterId}`"
        :aria-invalid="tooLong"
        class="max-h-40 min-h-11 flex-1 resize-none overflow-y-auto bg-transparent px-3 py-2.5 text-base text-gray-900 placeholder:text-gray-500 focus:outline-none disabled:cursor-not-allowed"
        @keydown.enter.exact="onEnter"
      />
      <button
        type="submit"
        :disabled="!canSubmit"
        :aria-label="strings.input.send"
        class="flex size-11 shrink-0 items-center justify-center rounded-full bg-blue-700 text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:bg-gray-200 disabled:text-gray-500"
      >
        <svg
          aria-hidden="true"
          viewBox="0 0 24 24"
          class="size-5"
          fill="none"
          stroke="currentColor"
          stroke-width="2.5"
          stroke-linecap="round"
          stroke-linejoin="round"
        >
          <path d="M12 19V5M5 12l7-7 7 7" />
        </svg>
      </button>
    </div>
    <div class="mt-1 flex items-start gap-2 px-3 text-sm">
      <!-- Always rendered, so screen readers announce the error when it appears. -->
      <p
        :id="statusId"
        aria-live="polite"
        class="flex min-h-5 flex-1 items-center gap-1 text-red-700"
      >
        <template v-if="error">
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
          <span>{{ error }}</span>
        </template>
      </p>
      <!-- Outside the live region: it changes on every keystroke. -->
      <p :id="counterId" class="shrink-0 text-gray-600">{{ wordCount }}</p>
    </div>
  </form>
</template>
