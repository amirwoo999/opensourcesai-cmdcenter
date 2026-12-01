import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import {
  candidatePorts,
  collectLlamacpp,
  modelFileName,
  portFromCommandLine,
  summariseServer,
} from "../src/collect/llamacpp.js";
import { buildLlamacpp } from "../src/derive/report.js";
import { renderReport } from "../src/derive/render.js";

test("candidate ports: explicit first, then env, then defaults, no duplicates", () => {
  const ports = candidatePorts({ explicit: [9000, 8080], env: { LLAMA_ARG_PORT: "9100" }, discovered: new Set([8500]) });
  assert.deepEqual(ports, [9000, 8080, 9100, 8500, 8081, 8082, 8083]);
  assert.deepEqual(candidatePorts({ explicit: [0, 70000], env: {}, discovered: new Set() }), [8080, 8081, 8082, 8083]);
});

test("ports come out of llama-server command lines and nothing else", () => {
  assert.equal(portFromCommandLine(String.raw`"C:\llama\llama-server.exe" -m model.gguf --port 9001`), 9001);
  assert.equal(portFromCommandLine("/opt/llama-server -m /m.gguf --port=8099 -c 8192"), 8099);
  assert.equal(portFromCommandLine("llama-server -m /m.gguf"), 8080);
  assert.equal(portFromCommandLine("node server.js --port 3000"), null);
});

test("model ids that are paths are reduced to a file name", () => {
  assert.equal(modelFileName(String.raw`C:\Users\someone\models\qwen.gguf`), "qwen.gguf");
  assert.equal(modelFileName("/home/someone/m/llama.gguf"), "llama.gguf");
  assert.equal(modelFileName("my-alias"), "my-alias");
});

test("a non-model server on the port is ignored", () => {
  assert.equal(summariseServer(8080, { health: { ok: false, status: 404, body: null }, props: { ok: false, status: 404 }, models: { ok: false, status: 404 } }), null);
  assert.equal(summariseServer(8080, { health: { status: null }, models: { status: null } }), null);
});

test("router mode reports every model with its own status", () => {
  const s = summariseServer(8080, {
    health: { ok: true, status: 200, body: { status: "ok" } },
    props: { ok: true, status: 200, body: { build_info: "b7000" } },
    models: { ok: true, status: 200, body: { data: [{ id: "a", owned_by: "llamacpp" }, { id: "b", owned_by: "llamacpp" }] } },
    router: { ok: true, status: 200, body: { data: [{ id: "a", status: { value: "loaded" } }, { id: "b", status: { value: "unloaded" } }] } },
  });
  assert.equal(s.routerMode, true);
  assert.deepEqual(s.models.map((m) => [m.name, m.loaded]), [["a", true], ["b", false]]);
});

function fakeLlamaServer() {
  const routes = {
    "/health": [200, { status: "ok" }],
    "/props": [200, { build_info: "b6000-abc", total_slots: 2, default_generation_settings: { n_ctx: 8192 }, model_path: "/home/someone/models/qwen2.5-7b-q4_k_m.gguf" }],
    "/v1/models": [200, { object: "list", data: [{ id: "/home/someone/models/qwen2.5-7b-q4_k_m.gguf", owned_by: "llamacpp", meta: { n_params: 7615616512, size: 4683072512, n_ctx_train: 32768 } }] }],
    "/slots": [200, [{ id: 0, is_processing: true }, { id: 1, is_processing: false }]],
  };
  const server = http.createServer((req, res) => {
    const route = routes[req.url];
    res.writeHead(route ? route[0] : 404, { "content-type": "application/json" });
    res.end(JSON.stringify(route ? route[1] : { error: "not found" }));
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

test("a running llama-server is found and described end to end", async () => {
  const server = await fakeLlamaServer();
  const port = server.address().port;
  try {
    const raw = await collectLlamacpp({ explicitPorts: [port] });
    const found = raw.servers.find((s) => s.port === port);
    assert.ok(found, "the fake server should be detected");
    assert.equal(found.kind, "llama.cpp");
    assert.equal(found.build, "b6000-abc");
    assert.equal(found.totalSlots, 2);
    assert.equal(found.busySlots, 1);
    assert.equal(found.models.length, 1);
    const m = found.models[0];
    assert.equal(m.name, "qwen2.5-7b-q4_k_m.gguf");
    assert.equal(m.contextLength, 8192);
    assert.equal(m.parameterCount, 7615616512);
    // No home directory may survive collection.
    assert.doesNotMatch(JSON.stringify(raw), /someone/);

    const report = buildLlamacpp(raw);
    assert.equal(report.detected, true);
    assert.ok(report.loadedModelCount >= 1);
    const text = renderReport({
      platform: {}, cpu: {}, memory: {}, gpu: null, appleMemory: null, vramSources: { claims: 0 },
      disagreements: [], ollama: { installed: false, loadedModels: [] }, llamacpp: report,
      limits: [], exportable: {},
    });
    assert.match(text, new RegExp(`port ${port}`));
    assert.match(text, /qwen2\.5-7b-q4_k_m\.gguf/);
  } finally {
    server.close();
  }
});
