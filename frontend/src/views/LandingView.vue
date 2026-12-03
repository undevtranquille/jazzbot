<script setup lang="ts">
import ChatInput from '../components/ChatInput.vue'
import { useChatStore } from '../stores/chat'
import { strings } from '../strings'

// send() adds the question at once, so App switches to the conversation view
// while the reply is pending.
const chat = useChatStore()
const version = __APP_VERSION__
// Read at setup, not at import: make sets it at build time, tests stub it.
const commit = import.meta.env.VITE_GIT_SHA || 'unknown'
</script>

<template>
  <main class="mx-auto flex min-h-dvh max-w-2xl flex-col justify-center gap-6 px-4 py-8">
    <div class="text-center">
      <h1 class="text-4xl font-bold text-gray-900">{{ strings.landing.title }}</h1>
      <p class="mt-3 text-lg text-gray-700">{{ strings.landing.tagline }}</p>
    </div>
    <p v-if="chat.expired" role="status" class="text-center text-red-700">
      {{ strings.landing.expired }}
    </p>
    <ChatInput v-model="chat.draft" :disabled="!chat.canSend" @send="chat.send" />
    <p class="text-center text-sm text-gray-600">{{ strings.landing.dataNote }}</p>
    <footer class="text-center text-xs text-gray-600">v{{ version }} · {{ commit }}</footer>
  </main>
</template>
