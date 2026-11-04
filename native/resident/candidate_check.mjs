#!/usr/bin/env node
// Bound the one-forward tree to the actual autoregressive WeVis runtime and a retained owner image.
// The producer owns model execution; this driver preserves every exact request/response.
import fs from 'node:fs';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';

const [binary, reference, requestPath, output] = process.argv.slice(2);
if (!output) throw Error('candidate_check.mjs BINARY REFERENCE REQUEST OUTPUT_DIRECTORY');
process.umask(0o077);
fs.mkdirSync(output, { mode: 0o700 });
const temporary = path.join(process.env.HOME, 'works/scratch', `wevis-lattice-${process.pid}`);
fs.mkdirSync(temporary, { mode: 0o700 });
const socket = path.join(temporary, 's');
const logPath = path.join(output, 'service.log');
const log = fs.openSync(logPath, 'wx', 0o600);
const sha = file => createHash('sha256').update(fs.readFileSync(file)).digest('hex');
fs.writeFileSync(path.join(output, 'binding.json'), JSON.stringify({
  driverSHA256: sha(new URL(import.meta.url)), binary, binarySHA256: sha(binary),
  reference, referenceSHA256: sha(reference), requestPath, requestSHA256: sha(requestPath),
}, null, 2), { flag: 'wx' });
const child = spawn(binary, ['--reference', reference, '--socket', socket, '--idle-seconds=300', '--external-gpu-lock'], { stdio: ['ignore', 'ignore', log] });
let exitState;
const exited = new Promise(resolve => child.once('exit', (code, signal) => { exitState = { code, signal }; resolve(exitState); }));
function waitForLog(pattern, timeoutMS) {
  return new Promise((resolve, reject) => {
    let watch, timer;
    const finish = (failure, value) => {
      clearTimeout(timer); watch?.close(); child.off('exit', onExit);
      failure ? reject(failure) : resolve(value);
    };
    const check = () => { const text = fs.readFileSync(logPath, 'utf8'); if (pattern.test(text)) finish(null, text); };
    const onExit = () => finish(Error(`Service exited before ${pattern}: ${JSON.stringify(exitState)}`));
    // The existing service log is appended in place; watch that vnode rather
    // than its directory so macOS reports the operation boundary reliably.
    watch = fs.watch(logPath, check);
    timer = setTimeout(() => finish(Error(`Timed out waiting for ${pattern}`)), timeoutMS);
    child.once('exit', onExit); check();
  });
}
async function call(id, request, closeOnLog) {
  const bytes = Buffer.from(JSON.stringify({ schema: 'wevisone-resident/v1', id, request }) + '\n');
  fs.writeFileSync(path.join(output, id + '.request.json'), bytes, { flag: 'wx' });
  const started = performance.now();
  const client = net.createConnection(socket);
  client.on('error', () => {});
  await new Promise((resolve, reject) => {
    client.once('connect', () => client.write(bytes, error => error ? reject(error) : resolve()));
    client.once('error', reject);
  });
  if (closeOnLog) {
    await waitForLog(closeOnLog, 30000);
    client.destroy();
    fs.writeFileSync(path.join(output, id + '.cancelled.json'), JSON.stringify({ id, event: closeOnLog.source, wallMS: performance.now() - started }), { flag: 'wx' });
    return null;
  }
  const raw = await new Promise((resolve, reject) => {
    const chunks = [];
    client.setTimeout(120000, () => client.destroy(Error(`${id} timed out`)));
    client.on('data', chunk => {
      chunks.push(chunk);
      if (chunk.includes(10)) { client.destroy(); resolve(Buffer.concat(chunks)); }
    });
    client.once('error', reject);
    client.once('end', () => reject(Error(`${id} ended before a reply`)));
  });
  fs.writeFileSync(path.join(output, id + '.response.json'), raw, { flag: 'wx' });
  const value = JSON.parse(raw);
  assert.equal(value.id, id);
  assert.equal(value.ok, true, JSON.stringify(value.error));
  console.log(JSON.stringify({ id, wallMS: performance.now() - started, timing: value.result.timing }));
  return value.result;
}
try {
  await waitForLog(/WEVIS_READY /, 15000);
  const original = JSON.parse(fs.readFileSync(requestPath, 'utf8'));
  const base = { ...original, max_pixels: 524288, max_new_tokens: 64, exempt_coord_penalty: false };
  const generation = await call('generation', base);
  assert.equal(generation.result.found, true, 'Owner image target was not found');
  const matchedBox = generation.result.box.xyxy_px;
  assert.equal(matchedBox.length, 4);
  const presence = await call('presence', { ...base, primitive: 'presence' });
  const candidates = [matchedBox, matchedBox, [50, 50, 250, 250]];
  const scores = await call('box-likelihood', { ...base, primitive: 'box_likelihood', candidate_boxes: candidates });
  const s = scores.result, p = presence.result;
  assert.equal(s.joint_log_probabilities.length, candidates.length);
  assert.equal(s.nearest_bin_token_ids.length, candidates.length);
  const firstToken = s.nearest_bin_token_ids[0][0];
  const firstTerm = s.nearest_bin_token_log_probabilities[0][0];
  const x1 = p.x1_probs[firstToken - 151669];
  assert.ok(x1 > 0 && Number.isFinite(x1), 'Presence x1 token has no positive mass');
  const firstTermErrorNats = Math.abs(firstTerm - Math.log(x1));
  const nearestTermsErrorNats = Math.abs(s.nearest_bin_log_probabilities[0] - s.nearest_bin_token_log_probabilities[0].reduce((a, b) => a + b, 0));
  const cornerWeightError = Math.max(...s.corner_weights.map(weights => Math.abs(weights.reduce((a, b) => a + b, 0) - 1)));
  const unnormalizedChoiceSum = s.choice_probabilities.reduce((a, b) => a + b, 0);
  const normalizedChoiceError = Math.abs(unnormalizedChoiceSum - 1);
  const duplicatedCandidateLogError = Math.abs(s.joint_log_probabilities[0] - s.joint_log_probabilities[1]);
  const duplicateChoiceError = Math.abs(s.choice_probabilities[0] - s.choice_probabilities[1]);
  const summary = { firstToken, firstTerm, presenceX1: x1, firstTermErrorNats, nearestTermsErrorNats,
    cornerWeightError, normalizedChoiceError, duplicatedCandidateLogError, duplicateChoiceError,
    treeRows: s.tree_rows, headRows: s.head_rows,
    scores: s.joint_log_probabilities, choices: s.choice_probabilities, generation: generation.timing, tree: scores.timing,
    sourceBox: matchedBox };
  fs.writeFileSync(path.join(output, 'comparison.json'), JSON.stringify(summary, null, 2), { flag: 'wx' });
  console.log(JSON.stringify(summary));
  // A discrepancy is retained and fails. This checks actual output; no fabricated pass.
  assert.ok(firstTermErrorNats <= 1e-4, 'Tree x1 log-probability differs from presence forward');
  assert.ok(nearestTermsErrorNats <= 1e-9, 'Nearest-bin terms do not sum to their reported score');
  assert.ok(cornerWeightError <= 1e-6, 'Interpolation corner weights do not sum to one');
  assert.ok(normalizedChoiceError <= 1e-9, 'Candidate probabilities do not sum to one');
  assert.ok(duplicatedCandidateLogError <= 1e-9, 'Duplicate candidate changed likelihood');
  assert.ok(duplicateChoiceError <= 1e-9, 'Duplicate candidates changed choice share');
  // A cancelled, real owner-image request must not leave the following request stalled.
  await call('disconnect-after-admission', { ...base, task: 'ocr', select: undefined, max_new_tokens: 512 }, /WEVIS_OPERATION_BEGIN disconnect-after-admission/);
  await call('after-disconnect', base);
} finally {
  if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
  await exited;
  fs.closeSync(log);
  if (!fs.existsSync(socket)) fs.rmdirSync(temporary);
}
