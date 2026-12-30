import process from "node:process";

import { generateChallenges, loadDetector } from "./vendor/lmfpd-sdk/index.js";

const AUTH_HEADERS = ["authorization", "x-api-key", "x-goog-api-key"];

function cleanMessage(value, secrets, limit = 500) {
  let text = value instanceof Error ? value.message : String(value ?? "");
  for (const secret of secrets) {
    if (secret) {
      text = text.replaceAll(secret, "[REDACTED]");
    }
  }
  return text
    .replace(/[\x00-\x1f\x7f-\x9f]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, limit);
}

function collectSecrets(input) {
  const found = [];
  const add = (value) => {
    if (typeof value === "string" && value.length >= 4) {
      found.push(value);
    }
  };
  add(input.apiKey);
  if (input.headers && typeof input.headers === "object") {
    for (const value of Object.values(input.headers)) {
      add(value);
    }
  }
  return [...new Set(found)].sort((left, right) => right.length - left.length);
}

function loadOptions() {
  const options = {};
  if (process.env.LMFPD_DATA_DIR) {
    options.source = process.env.LMFPD_DATA_DIR;
  }
  if (process.env.LMFPD_CACHE) {
    options.cache = process.env.LMFPD_CACHE;
  }
  return options;
}

function compactSamples(samples) {
  return Array.isArray(samples)
    ? samples.map((sample) => ({
        state: sample.state,
        count: sample.count,
        expected_count: sample.expected_count,
        response_model: sample.response_model,
        error: sample.error,
      }))
    : [];
}

function authHeader(format, apiKey) {
  if (format === "anthropic") {
    return ["x-api-key", apiKey];
  }
  if (format === "gemini") {
    return ["x-goog-api-key", apiKey];
  }
  return ["authorization", `Bearer ${apiKey}`];
}

async function detectRoute(input, detector) {
  const customHeaders = input.headers && typeof input.headers === "object" ? input.headers : {};
  const hasKey = Boolean(input.hasKey);
  const format = input.api === "messages" ? "anthropic" : input.api === "gemini" ? "gemini" : "openai";
  const originalFetch = globalThis.fetch;

  globalThis.fetch = async (url, init = {}) => {
    const headers = new Headers(init.headers || {});
    for (const name of AUTH_HEADERS) {
      headers.delete(name);
    }
    for (const [name, value] of Object.entries(customHeaders)) {
      if (value !== null && value !== undefined && String(value).trim()) {
        headers.set(name, String(value));
      }
    }
    if (hasKey) {
      const [name, value] = authHeader(format, input.apiKey);
      headers.set(name, value);
    }
    return originalFetch(url, { ...init, headers });
  };

  try {
    const result = await detector.detect({
      baseUrl: input.baseUrl,
      apiKey: hasKey ? input.apiKey : "DESKPET_UNUSED_API_KEY",
      model: input.model,
      api: input.api,
      stream: input.stream ?? true,
      strict: false,
      count: 3,
      parallel: 3,
      timeout: input.timeout ?? 120,
    });
    return {
      ok: !result.error,
      error: result.error ?? null,
      analysis: result.analysis ?? null,
      samples: compactSamples(result.samples),
      built_at: detector.builtAt,
    };
  } finally {
    globalThis.fetch = originalFetch;
  }
}

async function main() {
  let input = {};
  let secrets = [];
  try {
    const chunks = [];
    for await (const chunk of process.stdin) {
      chunks.push(chunk);
    }
    input = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
    secrets = collectSecrets(input);

    if (input.mode === "challenges") {
      process.stdout.write(JSON.stringify({
        ok: true,
        challenges: generateChallenges(input.count ?? 3),
      }));
      return;
    }

    const detector = await loadDetector(loadOptions());
    if (input.mode === "analyze") {
      const outputs = Array.isArray(input.outputs) ? input.outputs : [];
      process.stdout.write(JSON.stringify({
        ok: true,
        analysis: detector.analyze(outputs, { strict: false }),
        error: null,
        built_at: detector.builtAt,
      }));
      return;
    }
    if (input.mode === "detect") {
      process.stdout.write(JSON.stringify(await detectRoute(input, detector)));
      return;
    }
    throw new Error("未知检测模式");
  } catch (error) {
    process.stdout.write(JSON.stringify({
      ok: false,
      error: cleanMessage(error, secrets),
    }));
  }
}

main();
