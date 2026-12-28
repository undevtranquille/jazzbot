<script setup lang="ts">
// The model's reply as Markdown. A stopgap: the mixed-content view replaces this file.
import { Marked } from 'marked'
import { computed } from 'vue'

const props = defineProps<{ text: string }>()

const escape = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

// marked has no sanitizer: the reply is untrusted (the model reads tool results and user
// text), so raw HTML stays text, only http(s) links are kept, and no image is loaded.
const md = new Marked({
  breaks: true, // one newline is a line break, as in the plain-text bubble
  renderer: {
    html: ({ text }) => escape(text),
    image: ({ text }) => escape(text),
    link({ href, tokens }) {
      const label = this.parser.parseInline(tokens)
      if (!/^https?:\/\//i.test(href)) return label
      return `<a href="${escape(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`
    },
  },
})

const html = computed(() => md.parse(props.text, { async: false }))
</script>

<template>
  <!-- eslint-disable-next-line vue/no-v-html -- marked's output, its HTML escaped above -->
  <div class="markdown space-y-2" v-html="html" />
</template>
