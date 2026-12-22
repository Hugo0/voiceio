// Renders site/og/<slug>.png, and site/og.png for "home" (1200x630) from template.html with headless Chromium.
// Usage: PW_DIR=<dir with node_modules/playwright-core> CHROME=<chrome binary> node render.mjs [slug...]
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { mkdirSync, statSync } from "node:fs";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(join(process.env.PW_DIR || here, "x.js"));
const { chromium } = require("playwright-core");

export const CARDS = {
  "home":                      { k: "// free · local · open source", t: "Talk. It types. It\u00a0learns you.", s: "Voice dictation for Linux and macOS. Into any app, on your own computer." },
  "vs":                        { k: "// compare · 2026", t: "Best dictation tools compared (2026)", s: "voiceio, Voxtype, Wispr Flow, Superwhisper, Aqua Voice & more — side by side." },
  "voxtype":                   { k: "// compare", t: "voiceio vs Voxtype", s: "Two local, open-source Linux dictation tools. Where each one fits." },
  "aqua-voice":                { k: "// compare", t: "voiceio vs Aqua Voice", s: "Cloud dictation vs local, open-source dictation that learns your voice." },
  "wispr-flow":                { k: "// compare", t: "voiceio vs Wispr Flow", s: "Cloud dictation vs local, open-source dictation that learns your voice." },
  "superwhisper":              { k: "// compare", t: "voiceio vs Superwhisper", s: "Polished and closed source vs open source and tuned on your voice." },
  "dragon":                    { k: "// compare", t: "voiceio vs Dragon", s: "Windows speech recognition vs local, open-source dictation for Linux and macOS." },
  "nerd-dictation":            { k: "// compare", t: "voiceio vs nerd-dictation", s: "Two offline, open-source Linux dictation tools. Where each one fits." },
  "talon":                     { k: "// compare", t: "voiceio vs Talon", s: "Hands-free computer control vs dictation that learns your voice." },
  "whisper":                   { k: "// compare", t: "voiceio and Whisper", s: "From speech model to dictation app: what voiceio adds." },
  "fine-tune-parakeet":        { k: "// guide", t: "Fine-tune Parakeet on your voice", s: "LoRA fine-tune Parakeet-TDT-0.6b-v2 on a GPU, run int8 at ~12x RT on CPU." },
  "linux-voice-dictation":     { k: "// guide", t: "Voice dictation on Linux", s: "Speak into any app on Wayland or X11. Local, private, open source." },
  "offline-speech-to-text":    { k: "// guide", t: "Offline speech to text", s: "Dictation that runs on your own computer, with no cloud and no account." },
  "whisper-dictation-wayland": { k: "// guide", t: "Whisper dictation on Wayland", s: "Live Whisper dictation into any Wayland app through IBus." },
};

const out = join(here, "..", "..", "og");
mkdirSync(out, { recursive: true });
const only = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: process.env.CHROME });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
for (const [slug, c] of Object.entries(CARDS)) {
  if (only.length && !only.includes(slug)) continue;
  const url = pathToFileURL(join(here, "template.html")) + "?" + new URLSearchParams(c);
  await page.goto(url);
  await page.waitForSelector("body[data-ready]");
  const file = slug === "home" ? join(out, "..", "og.png") : join(out, slug + ".png");
  await page.screenshot({ path: file, type: "png" });
  console.log(slug, Math.round(statSync(file).size / 1024) + " KB");
}
await browser.close();
