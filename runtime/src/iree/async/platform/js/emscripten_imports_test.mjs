// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';

import {createImports} from './proactor_imports.mjs';

// Exercise the exact EM_JS bodies without requiring an Emscripten build.
const template = readFileSync(new URL('./emscripten_imports.c.in', import.meta.url), 'utf8');
function emJs(name, parameters) {
  const start = template.indexOf('{', template.indexOf(`, ${name},`));
  const end = template.indexOf('\n});', start);
  return new Function('Module', ...parameters,
      template.slice(start + 1, end).replace('@IREE_WASM_IMPORTS@', ''));
}
const initialize = emJs('iree_async_emscripten_initialize', ['wasmMemory', 'createWasmImports']);
const registerPoll = emJs('iree_async_emscripten_register_poll', ['proactor', 'callback', 'pointer_bits']);
const unregisterPoll = emJs('iree_async_emscripten_unregister_poll', ['proactor']);
const registerToken = emJs('iree_async_emscripten_register_token', ['proactor', 'token']);
const drain = emJs('iree_async_emscripten_drain', ['proactor', 'buffer', 'capacity']);
const startTimer = emJs('iree_async_emscripten_start_timer', ['proactor', 'token', 'deadline_ns']);
const cancelTimer = emJs('iree_async_emscripten_cancel_timer', ['proactor', 'token']);

function setup(pointerBits = 64, capacity = 16) {
  const memory = new WebAssembly.Memory({initial: 1});
  const module = {wasmTable: new Map()};
  initialize(module, memory, context => ({iree_proactor: createImports(context)}));
  const host = module.ireeAsyncHost;
  const received = new Map();
  return {
    module, host, received,
    add(id) {
      if (pointerBits === 64) id = BigInt(id);
      received.set(id, []);
      module.wasmTable.set(id, () => {
        const count = drain(module, id, 0, capacity);
        const entries = new Uint32Array(memory.buffer, 0, count * 2);
        for (let i = 0; i < count; ++i) {
          received.get(id).push([entries[i * 2], entries[i * 2 + 1]]);
        }
      });
      registerPoll(module, id, id, pointerBits);
      return id;
    },
    token(id, token) { return registerToken(module, id, token); },
  };
}
const tick = () => new Promise(resolve => setTimeout(resolve, 0));

for (const pointerBits of [32, 64]) {
  test(`completions with identical local tokens stay with their owner (${pointerBits})`, async () => {
    const state = setup(pointerBits);
    const first = state.add(1);
    const second = state.add(2);
    const firstToken = state.token(first, 0);
    const secondToken = state.token(second, 0);
    assert.notEqual(firstToken, secondToken);
    state.host.context.complete(secondToken, 7);
    state.host.context.complete(firstToken, 0);
    await tick();
    assert.deepEqual(state.received.get(first), [[0, 0]]);
    assert.deepEqual(state.received.get(second), [[0, 7]]);
    assert.equal(state.host.tokens.size, 0);
  });
}

test('partial drains reschedule the owner without losing completions', async () => {
  const state = setup(64, 2);
  state.add(1);  // Idle proactor is polled first.
  const owner = state.add(2);
  for (let token = 0; token < 5; ++token) {
    state.host.context.complete(state.token(owner, token), 0);
  }
  state.host.context.memory.grow(1);  // Drain must use the current memory buffer.
  await tick();
  assert.deepEqual(state.received.get(owner), [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]);
});

test('timer cancellation affects only its owner', async () => {
  const state = setup();
  const first = state.add(1);
  const second = state.add(2);
  const deadline = BigInt(Math.round(performance.now() * 1e6)) + 5_000_000n;
  startTimer(state.module, first, 0, deadline);
  startTimer(state.module, second, 0, deadline);
  assert.equal(cancelTimer(state.module, first, 0), 1);
  await new Promise(resolve => setTimeout(resolve, 15));
  assert.deepEqual(state.received.get(first), []);
  assert.deepEqual(state.received.get(second), [[0, 0]]);
  assert.equal(state.host.tokens.size, 0);
});

test('cancelling a fired timer preserves its queued completion', async () => {
  const state = setup();
  const owner = state.add(1);
  state.host.context.exports.proactor_drain = () => {};
  startTimer(state.module, owner, 0, 0n);
  await new Promise(resolve => setTimeout(resolve, 5));
  assert.equal(cancelTimer(state.module, owner, 0), 0);
  assert.equal(drain(state.module, owner, 0, 1), 1);
  assert.equal(state.host.tokens.size, 0);
});

test('destroying an owner removes pending tokens and ignores late delivery', async () => {
  const state = setup();
  const owner = state.add(1);
  const wireToken = state.token(owner, 0);
  startTimer(state.module, owner, 1,
      BigInt(Math.round(performance.now() * 1e6)) + 5_000_000n);
  unregisterPoll(state.module, owner);
  state.host.context.complete(wireToken, 0);
  await new Promise(resolve => setTimeout(resolve, 15));
  assert.equal(state.host.proactors.size, 0);
  assert.equal(state.host.tokens.size, 0);
  assert.deepEqual(state.received.get(owner), []);
});

test('reusing an owner address does not deliver an old completion to it', async () => {
  const state = setup();
  const owner = state.add(1);
  const oldToken = state.token(owner, 0);
  unregisterPoll(state.module, owner);
  state.add(1);
  const newToken = state.token(owner, 0);
  state.host.context.complete(oldToken, 7);
  state.host.context.complete(newToken, 0);
  await tick();
  assert.deepEqual(state.received.get(owner), [[0, 0]]);
});

test('a second library initialization preserves pending completions', async () => {
  const state = setup();
  const owner = state.add(1);
  const wireToken = state.token(owner, 0);
  initialize(state.module, state.host.context.memory,
      context => ({iree_proactor: createImports(context)}));
  state.host.context.complete(wireToken, 0);
  await tick();
  assert.deepEqual(state.received.get(owner), [[0, 0]]);
});

test('wire-token wraparound does not reuse a pending token', async () => {
  const state = setup();
  const owner = state.add(1);
  state.host.nextToken = 0xffffffff;
  const last = state.token(owner, -1);  // wasm i32 argument for UINT32_MAX.
  const zero = state.token(owner, 0);
  state.host.nextToken = 0xffffffff;
  const next = state.token(owner, 1);
  assert.equal(last, 0xffffffff);
  assert.equal(zero, 0);
  assert.equal(next, 1);
  for (const token of [last, zero, next]) state.host.context.complete(token, 0);
  await tick();
  assert.deepEqual(state.received.get(owner), [[0xffffffff, 0], [0, 0], [1, 0]]);
});
