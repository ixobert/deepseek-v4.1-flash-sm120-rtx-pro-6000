#!/usr/bin/env node
// Minimal Pi host: load the real generated extension, then exercise its API.
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const extensionPath = args[args.indexOf('-e') + 1];
const selectedModel = args[args.indexOf('--model') + 1];
assert.equal(args[args.indexOf('--provider') + 1], 'ds');
assert.ok(args.includes('--no-session'));
let config;
const extension = await import(pathToFileURL(extensionPath).href);
await extension.default({
  registerProvider(name, value) {
    assert.equal(name, 'ds');
    config = value;
  },
});
assert.equal(config.api, 'openai-responses');
assert.ok(config.models.some(model => model.id === selectedModel));
const url = new URL(config.baseUrl);
assert.equal(url.hostname, '127.0.0.1');
if (process.env.DS_TEST_PI_EXPECT_BASE) {
  assert.equal(config.baseUrl, process.env.DS_TEST_PI_EXPECT_BASE);
} else {
  assert.notEqual(url.port, '8000');
  assert.notEqual(url.port, '8001');
  assert.notEqual(url.port, '8002');
}
const modelsResponse = await fetch(`${config.baseUrl}/models`);
assert.ok(modelsResponse.ok);
const catalog = await modelsResponse.json();
assert.deepEqual(catalog.data.map(model => model.id).sort(), config.models.map(model => model.id).sort());

async function generate(body) {
  const response = await fetch(`${config.baseUrl}/responses`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: selectedModel, stream: true, max_output_tokens: 32, ...body }),
    signal: AbortSignal.timeout(10000),
  });
  assert.ok(response.ok, await (!response.ok ? response.text() : Promise.resolve('')));
  const events = await response.text();
  // Token-limited responses legitimately end with response.incomplete.
  assert.match(events, /event: response\.(?:completed|incomplete)\n/);
  assert.ok(events.includes('cached_tokens'), events);
  return events;
}

const toolEvents = await generate({
  input: 'Read the CUDA source',
  reasoning: { effort: 'medium' },
  tools: [{ type: 'function', name: 'read_file', parameters: { type: 'object', properties: { path: { type: 'string' } } } }],
});
assert.match(toolEvents, /response\.reasoning_(?:summary_)?text\.delta/);
assert.ok(toolEvents.includes('response.function_call_arguments.delta'), toolEvents);
const answerEvents = await generate({
  input: [
    { type: 'message', role: 'user', content: 'Read the CUDA source' },
    { type: 'function_call', call_id: 'call_test', name: 'read_file', arguments: '{"path":"src/lib.rs"}' },
    { type: 'function_call_output', call_id: 'call_test', output: 'CUDA source contents' },
    { type: 'message', role: 'user', content: 'Now write Fibonacci' },
  ],
  reasoning: { effort: 'none' },
});
assert.ok(answerEvents.includes('response.output_text.delta'), answerEvents);
assert.ok(answerEvents.includes('COHERENT_PY_OK'), answerEvents);
writeFileSync(process.env.DS_TEST_PI_REPORT, JSON.stringify({ baseUrl: config.baseUrl, extensionPath }));
process.exit(Number(process.env.DS_TEST_PI_EXIT ?? 0));
