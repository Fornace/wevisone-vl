#!/usr/bin/env node
// Run the real resident producer on one retained production request, saving every
// input/output before comparing it. Invoked under fornace-gpu-lock, never bypasses it.
import fs from 'node:fs';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';

const [binary, reference, requestPath, baselinePath, out, planPath] = process.argv.slice(2);
if (!out) throw new Error('compare.mjs BINARY REFERENCE REQUEST BASELINE OUTPUT_DIRECTORY');
process.umask(0o077);
fs.mkdirSync(out, { mode: 0o700 });
const socket = path.join(process.env.HOME, 'works/scratch', `wevis-${process.pid}`, 's');
fs.mkdirSync(path.dirname(socket), { mode: 0o700, recursive: true });
const log = fs.openSync(path.join(out, 'service.log'), 'wx', 0o600);
const digest = p => createHash('sha256').update(fs.readFileSync(p)).digest('hex');
fs.writeFileSync(path.join(out, 'binding.json'), JSON.stringify({ driverSHA256: digest(new URL(import.meta.url)), binary, binarySHA256: digest(binary), reference, referenceSHA256: digest(reference), requestPath, requestSHA256: digest(requestPath), baselinePath, baselineSHA256: digest(baselinePath) }, null, 2));
const child = spawn(binary, ['--reference', reference, '--socket', socket, '--idle-seconds=300', '--external-gpu-lock'], { stdio: ['ignore', 'ignore', log] });
const exited = once(child, 'exit');
let timeout;
try {
  const ready = new Promise((resolve, reject) => {
    const watch = fs.watch(path.dirname(socket), () => { if (fs.existsSync(socket)) { watch.close(); resolve(); } });
    if (fs.existsSync(socket)) { watch.close(); resolve(); }
    child.once('exit', (code, sig) => { watch.close(); reject(new Error(`Service exited before ready: ${code}/${sig}`)); });
    timeout = setTimeout(() => { watch.close(); reject(new Error('Service readiness timed out')); }, 15000);
  });
  await ready;
  clearTimeout(timeout);
  const request = JSON.parse(fs.readFileSync(requestPath, 'utf8'));
  request.max_pixels = 524288;
  request.max_new_tokens = 64;
  request.exempt_coord_penalty = false;
  const call = async (id, actualRequest = request, cancelAfterWrite = false) => {
    const envelope = { schema: 'wevisone-resident/v1', id, request: actualRequest };
    const bytes = Buffer.from(JSON.stringify(envelope) + '\n');
    fs.writeFileSync(path.join(out, id + '.request.json'), bytes, { flag: 'wx' });
    const started = performance.now();
    const raw = await new Promise((resolve, reject) => {
      const client = net.createConnection(socket);
      const chunks = [];
      client.setTimeout(180000, () => { client.destroy(new Error('Native request timed out')); });
      client.once('connect', () => client.write(bytes, () => {
        if (cancelAfterWrite) { client.destroy(); resolve(null); }
      }));
      client.on('data', data => {
        chunks.push(data);
        if (data.includes(10)) {
          const body = Buffer.concat(chunks);
          client.destroy();
          resolve(body);
        }
      });
      client.once('error', reject);
      client.once('end', () => { if (!chunks.length) reject(new Error('Empty service response')); });
    });
    const wallMS = performance.now() - started;
    if (raw === null) {
      fs.writeFileSync(path.join(out, id + '.cancelled.json'), JSON.stringify({ id, cancelledAfterWrite: true, wallMS }), { flag: 'wx' });
      return { cancelled: true, wallMS };
    }
    fs.writeFileSync(path.join(out, id + '.response.json'), raw, { flag: 'wx' });
    const response = JSON.parse(raw);
    assert.equal(response.id, id);
    assert.equal(response.ok, true, JSON.stringify(response.error));
    console.log(JSON.stringify({ id, wallMS, text: response.result.result.response, box: response.result.result.box,
      found: response.result.result.found, vision: response.result.runtime?.vision ?? response.result.vision,
      presence: response.result.primitive === 'presence' ? { present: response.result.result.p_present, absent: response.result.result.p_absent, residual: response.result.result.residual_mass } : undefined,
      timing: response.result.timing }));
    return { result: response.result, wallMS };
  };
  const cold = await call('cold');
  const warm = await call('warm');
  const baseline = JSON.parse(fs.readFileSync(baselinePath, 'utf8'));
  const summary = { coldMS: cold.wallMS, warmMS: warm.wallMS,
    warmCacheHit: warm.result.runtime.vision.prefix_kv_cache_hit,
    repeatTokensEqual: JSON.stringify(cold.result.tokens.ids) === JSON.stringify(warm.result.tokens.ids),
    baselineResponseEqual: baseline.result.response === warm.result.result.response,
    baselineBoxEqual: JSON.stringify(baseline.result.box.bins_1000) === JSON.stringify(warm.result.result.box?.bins_1000),
    baselineResponse: baseline.result.response, residentResponse: warm.result.result.response };
  summary.cases = [];
  if (planPath) {
    const plan = JSON.parse(fs.readFileSync(planPath, 'utf8'));
    fs.copyFileSync(planPath, path.join(out, 'plan.json'), fs.constants.COPYFILE_EXCL);
    for (const spec of plan) {
      const payload = { ...JSON.parse(fs.readFileSync(spec.request_path, 'utf8')), ...spec.overrides };
      const result = await call(spec.id, payload, spec.cancel_after_write === true);
      const row = { id: spec.id, wallMS: result.wallMS };
      if (result.cancelled) {
        row.cancelled = true;
        summary.cases.push(row);
        fs.writeFileSync(path.join(out, 'progress.json'), JSON.stringify(summary, null, 2));
        continue;
      }
      if (spec.baseline_path) {
        const base = JSON.parse(fs.readFileSync(spec.baseline_path, 'utf8'));
        row.baselineResponseEqual = base.result.response === result.result.result.response;
        row.baselineBoxesEqual = JSON.stringify(base.result.boxes.map(b => b.bins_1000)) === JSON.stringify(result.result.result.boxes.map(b => b.bins_1000));
      }
      if (spec.expected_found !== undefined) {
        row.foundMatches = spec.expected_found === result.result.result.found;
      }
      if (spec.expected_presence !== undefined) {
        const p = result.result.result;
        row.presenceMatches = spec.expected_presence ? p.p_present > p.p_absent && p.p_present > p.residual_mass
          : p.p_absent > p.p_present && p.p_absent > p.residual_mass;
      }
      summary.cases.push(row);
      fs.writeFileSync(path.join(out, 'progress.json'), JSON.stringify(summary, null, 2));
    }
  }
  fs.writeFileSync(path.join(out, 'comparison.json'), JSON.stringify(summary, null, 2), { flag: 'wx' });
  console.log(JSON.stringify(summary));
  assert.equal(summary.repeatTokensEqual, true, 'Resident repeat changed tokens');
  assert.equal(summary.warmCacheHit, true, 'No warm prefix cache hit');
  assert.equal(summary.baselineResponseEqual, true, 'Resident output differs from retained one-shot producer');
  assert.equal(summary.baselineBoxEqual, true, 'Resident box differs from retained producer');
  for (const row of summary.cases) {
    if (row.baselineResponseEqual !== undefined) assert.equal(row.baselineResponseEqual, true, `${row.id}: text differs from retained producer`);
    if (row.baselineBoxesEqual !== undefined) assert.equal(row.baselineBoxesEqual, true, `${row.id}: box bins differ from retained producer`);
    if (row.foundMatches !== undefined) assert.equal(row.foundMatches, true, `${row.id}: found differs from expected`);
    if (row.presenceMatches !== undefined) assert.equal(row.presenceMatches, true, `${row.id}: primitive presence differs from expected`);
  }
} finally {
  clearTimeout(timeout);
  if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
  await exited;
  fs.closeSync(log);
  // The producer removes only its own bound socket. Keep a leftover socket as failure evidence.
  if (!fs.existsSync(socket)) fs.rmdirSync(path.dirname(socket));
}
