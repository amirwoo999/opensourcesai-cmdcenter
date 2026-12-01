// llama.cpp collection — finds llama-server instances on THIS machine and
// reports which models they are serving.
//
// LOOPBACK BY CONSTRUCTION, like chat/openai.js: every endpoint here is built
// from a PORT, never a host. There is no address input, so nothing in this
// module can be pointed at another machine.
//
// HOW SERVERS ARE FOUND
//   1. Ports the user named (--llamacpp-port, repeatable or comma-separated).
//   2. LLAMA_ARG_PORT, the env var llama-server itself reads for its port.
//   3. llama-server's default port (8080) and the next few, where people
//      usually put a second or third instance.
//   4. On a full collect only (it spawns a process, too slow for the 2s poll):
//      the --port of every running llama-server process. Only the NUMBER is
//      kept — a command line carries model paths, and a path carries the
//      user's home directory, so it never leaves this module.
//
// Refused loopback connections fail in milliseconds, so probing a handful of
// closed ports on every poll is cheap.
//
// WHAT llama.cpp DOES NOT REPORT: how much of a model sits in VRAM. Ollama's
// /api/ps has size_vram; llama-server has no equivalent. Residency therefore
// stays null here, never estimated.

import { run } from "./exec.js";

export const DEFAULT_LLAMACPP_PORTS = [8080, 8081, 8082, 8083];

/** Ports discovered from running processes, remembered between polls. */
let discoveredPorts = new Set();

function validPort(n) {
  return Number.isInteger(n) && n > 0 && n < 65536;
}

/** PURE. Explicit ports first, then the env var, then defaults and discovered. */
export function candidatePorts({ explicit = [], env = process.env, discovered = discoveredPorts } = {}) {
  const ordered = [...explicit];
  const fromEnv = Number(env.LLAMA_ARG_PORT);
  if (validPort(fromEnv)) ordered.push(fromEnv);
  ordered.push(...discovered, ...DEFAULT_LLAMACPP_PORTS);
  return [...new Set(ordered.filter(validPort))];
}

/**
 * PURE. Pull the listening port out of one llama-server command line. Returns
 * the default 8080 when the process was started without --port, and null
 * when the line is not a llama-server at all.
 */
export function portFromCommandLine(line) {
  if (typeof line !== "string" || !/llama-server|llama_server/i.test(line)) return null;
  const match = line.match(/(?:^|\s)--?port[\s=]+(\d{1,5})\b/);
  const port = match ? Number(match[1]) : 8080;
  return validPort(port) ? port : null;
}

/** Find ports of running llama-server processes. Numbers only; see header. */
export async function discoverProcessPorts(platform = process.platform) {
  const res =
    platform === "win32"
      ? await run(
          "powershell.exe",
          [
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name LIKE 'llama-server%'\" | ForEach-Object { $_.CommandLine }",
          ],
          { timeout: 8000 },
        )
      : await run("ps", ["-eo", "args"], { timeout: 4000 });
  if (!res.ok) return [];
  const ports = res.stdout
    .split(/\r?\n/)
    .map(portFromCommandLine)
    .filter((p) => p !== null);
  discoveredPorts = new Set(ports);
  return [...discoveredPorts];
}

async function getJson(url, timeoutMs) {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
    let body = null;
    try {
      body = await res.json();
    } catch {
      body = null;
    }
    return { ok: res.ok, status: res.status, body };
  } catch {
    return { ok: false, status: null, body: null };
  }
}

/** PURE. A model path becomes just its file name — no directories, no username. */
export function modelFileName(value) {
  if (typeof value !== "string" || value === "") return null;
  const parts = value.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : null;
}

/**
 * PURE. Turn the raw responses from one port into a server summary, or null
 * when nothing OpenAI-compatible answered there.
 */
export function summariseServer(port, { health, props, models, router, slots }) {
  const answered = [health, props, models].some((r) => r && r.status !== null);
  if (!answered) return null;
  const list = Array.isArray(models?.body?.data) ? models.body.data : null;
  // Something is listening, but it is not an OpenAI-compatible model server
  // (a dev server on 8080, say). Not ours to report.
  if (!list && !props?.ok && health?.status !== 503) return null;

  const p = props?.ok ? props.body ?? {} : {};
  const isLlamacpp =
    Boolean(p.build_info || p.default_generation_settings || p.total_slots !== undefined) ||
    (list ?? []).some((m) => m?.owned_by === "llamacpp");

  // Router mode (llama-server --models-dir / presets) lists every model it can
  // serve on /models, each with a load status. Single-model servers do not.
  const routerStatus = new Map();
  if (Array.isArray(router?.body?.data)) {
    for (const m of router.body.data) {
      const status = typeof m?.status === "string" ? m.status : m?.status?.value;
      if (typeof m?.id === "string") routerStatus.set(m.id, status ?? null);
    }
  }

  const slotList = Array.isArray(slots?.body) ? slots.body : null;
  const busySlots = slotList ? slotList.filter((s) => s?.is_processing || s?.state === 1).length : null;
  const ctxFromProps = p.default_generation_settings?.n_ctx ?? p.n_ctx ?? null;
  const loading = health?.status === 503;

  const ids = new Set((list ?? []).map((m) => m?.id).filter((id) => typeof id === "string"));
  for (const id of routerStatus.keys()) ids.add(id);

  const modelEntries = [...ids].map((id) => {
    const m = (list ?? []).find((x) => x?.id === id) ?? {};
    const meta = m.meta ?? {};
    const status = routerStatus.has(id) ? routerStatus.get(id) : loading ? "loading" : "loaded";
    return {
      // Ids are often a full path when the server was started with -m and no
      // --alias; keep the file name only.
      name: modelFileName(id) ?? id,
      status,
      loaded: status === "loaded",
      sizeBytes: Number.isFinite(meta.size) ? meta.size : null,
      parameterCount: Number.isFinite(meta.n_params) ? meta.n_params : null,
      trainedContextLength: Number.isFinite(meta.n_ctx_train) ? meta.n_ctx_train : null,
      // The window the server actually runs with (-c). Only meaningful for the
      // model a single-model server has loaded.
      contextLength: routerStatus.size === 0 && Number.isFinite(ctxFromProps) ? ctxFromProps : null,
    };
  });

  // A single-model server still loading its weights has no /v1/models yet.
  if (modelEntries.length === 0 && p.model_path) {
    modelEntries.push({
      name: modelFileName(p.model_path),
      status: loading ? "loading" : "loaded",
      loaded: !loading,
      sizeBytes: null,
      parameterCount: null,
      trainedContextLength: null,
      contextLength: Number.isFinite(ctxFromProps) ? ctxFromProps : null,
    });
  }

  return {
    port,
    kind: isLlamacpp ? "llama.cpp" : "openai-compatible",
    status: loading ? "loading" : health?.ok || list ? "ok" : "unknown",
    build: typeof p.build_info === "string" ? p.build_info : null,
    routerMode: routerStatus.size > 0,
    totalSlots: Number.isFinite(p.total_slots) ? p.total_slots : slotList ? slotList.length : null,
    busySlots,
    models: modelEntries,
  };
}

async function probePort(port, timeoutMs) {
  const base = `http://127.0.0.1:${port}`;
  const health = await getJson(`${base}/health`, timeoutMs);
  // Nothing listening: skip the remaining requests entirely.
  if (health.status === null) {
    const models = await getJson(`${base}/v1/models`, timeoutMs);
    if (models.status === null) return null;
    return summariseServer(port, { health, models });
  }
  const [props, models, router, slots] = await Promise.all([
    getJson(`${base}/props`, timeoutMs),
    getJson(`${base}/v1/models`, timeoutMs),
    getJson(`${base}/models`, timeoutMs),
    getJson(`${base}/slots`, timeoutMs),
  ]);
  return summariseServer(port, { health, props, models, router, slots });
}

/**
 * Probe every candidate port. `discover` additionally scans running processes
 * for llama-server ports — the full collect does this, the live poll does not.
 */
export async function collectLlamacpp({ explicitPorts = [], discover = false, timeoutMs = 1500 } = {}) {
  if (discover) await discoverProcessPorts();
  const ports = candidatePorts({ explicit: explicitPorts });
  const results = await Promise.all(ports.map((port) => probePort(port, timeoutMs)));
  const servers = results.filter(Boolean);
  return {
    probedPorts: ports,
    servers,
    reachable: servers.length > 0,
  };
}
