<script setup lang="ts">
import { storeToRefs } from 'pinia'
import { useChatStore } from './stores/chat'
import ConversationView from './views/ConversationView.vue'
import LandingView from './views/LandingView.vue'

// The view follows the store, no router: an empty conversation is the landing.
const chat = useChatStore()
const { messages } = storeToRefs(chat)
chat.load()
</script>

<template>
  <LandingView v-if="messages.length === 0" />
  <ConversationView v-else />
</template>
