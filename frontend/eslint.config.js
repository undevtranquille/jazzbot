import pluginVue from 'eslint-plugin-vue'
import { defineConfig } from 'eslint/config'
import tseslint from 'typescript-eslint'

export default defineConfig(
  { ignores: ['dist/'] },
  tseslint.configs.recommended,
  // flat/essential: correctness rules only, no layout rules, so it never fights Prettier.
  pluginVue.configs['flat/essential'],
  {
    // vue-eslint-parser reads the template; the <script lang="ts"> goes to the TS parser.
    files: ['**/*.vue'],
    languageOptions: { parserOptions: { parser: tseslint.parser } },
  },
  {
    // Not in flat/essential. Messages are untrusted text: Vue interpolation only, never raw HTML.
    rules: { 'vue/no-v-html': 'error' },
  },
)
