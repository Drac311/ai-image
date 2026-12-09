// The Qwen3 tokenizer Klein's text encoder expects, built from the three files that ship with
// this package (tokenizer/): tokenizer.json, tokenizer_config.json, chat_template.jinja.
// `PreTrainedTokenizer` is @huggingface/transformers'; it is imported on demand unless the caller
// hands one in (a vendored build, a different version).

/** Directory the package's own tokenizer files are served from. Unbundled, it is the real
 *  path; a bundler cannot emit a directory, so pass `tokenizerUrl` to a copy of tokenizer/. */
export const TOKENIZER_URL = new URL(
  /* @vite-ignore */ "../tokenizer/",
  import.meta.url,
).href;

// Small JSON/text files: a phone drops connections mid-run ("Load failed"); retry with a backoff
// like the big downloads instead of failing the tap.
export async function fetchSmall(
  url,
  as = "json",
  tries = 4,
  fetchImpl = fetch,
) {
  for (let i = 0; ; i++) {
    try {
      const r = await fetchImpl(url);
      if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
      return as === "json" ? await r.json() : await r.text();
    } catch (e) {
      if (i >= tries) throw e;
      await new Promise((f) => setTimeout(f, 500 * 2 ** i));
    }
  }
}

export async function loadTokenizerClass(PreTrainedTokenizer) {
  if (PreTrainedTokenizer) return PreTrainedTokenizer;
  const m = await import("@huggingface/transformers");
  return m.PreTrainedTokenizer;
}

/** Load the tokenizer from `base` (a directory URL, trailing slash optional). */
export async function loadTokenizer({
  base = TOKENIZER_URL,
  PreTrainedTokenizer,
  retries = 4,
  fetchImpl = fetch,
} = {}) {
  const dir = base.endsWith("/") ? base : base + "/";
  const Tok = await loadTokenizerClass(PreTrainedTokenizer);
  const [tokJSON, tokCfg] = await Promise.all([
    fetchSmall(`${dir}tokenizer.json`, "json", retries, fetchImpl),
    fetchSmall(`${dir}tokenizer_config.json`, "json", retries, fetchImpl),
  ]);
  if (!tokCfg.chat_template) {
    try {
      tokCfg.chat_template = await fetchSmall(
        `${dir}chat_template.jinja`,
        "text",
        1,
        fetchImpl,
      );
    } catch {}
  }
  return new Tok(tokJSON, tokCfg);
}

/** Prompt -> { ids: number[], mask: BigInt64Array } of length `maxLen`, through the chat
 *  template the text encoder was distilled with (user turn, no thinking). */
export function encodePromptIds(tok, prompt, maxLen = 128) {
  const text = tok.apply_chat_template([{ role: "user", content: prompt }], {
    tokenize: false,
    add_generation_prompt: true,
    enable_thinking: false,
  });
  const enc = tok(text, {
    padding: "max_length",
    truncation: true,
    max_length: maxLen,
  });
  const ids = Array.from(enc.input_ids.data.slice(0, maxLen), Number);
  const mask = BigInt64Array.from(
    enc.attention_mask.data.slice(0, maxLen),
    (x) => BigInt(x),
  );
  return { ids, mask };
}
