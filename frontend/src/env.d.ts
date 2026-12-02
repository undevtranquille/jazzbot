// Set by the `define` in vite.config.ts, from package.json.
declare const __APP_VERSION__: string

interface ImportMetaEnv {
  // The commit SHA, exported by make at build time; absent outside make.
  readonly VITE_GIT_SHA?: string
}
