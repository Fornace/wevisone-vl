#!/usr/bin/env node
// Run the real resident producer and retain every owner-image request and reply.
// Invoked under fornace-gpu-lock with the candidate service's external-lock check.
import fs from 'node:fs';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';

const [binary, reference, requestPath, baselinePath, out, planPath] = process.argv.slice(2);
if (!out) throw new Error('owner_image_check.mjs BINARY REFERENCE REQUEST BASELINE OUTPUT_DIRECTORY [PLAN]');
process.umask(0o077);
fs.mkdirSync(out, { mode: 0o700 });
const scratch = path.join(process.env.HOME, 'works/scratch', `wevis-owner-${process.pid}`);
fs.mkdirSync(scratch, { mode: 0o700 });
const socket = path.join(scratch, 's');
const logPath = path.join(out, 'service.log');
const log = fs.openSync(logPath, 'wx', 0o600);
const digest = p => createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const binding = { driverSHA256: digest(new URL(import.meta.url)), binary, binarySHA256: digest(binary), reference,
  referenceSHA256: digest(reference), requestPath, requestSHA256: digest(requestPath), baselinePath,
  baselineSHA256: digest(baselinePath), planPath, planSHA256: planPath ? digest(planPath) : null };
fs.writeFileSync(path.join(out, 'binding.json'), JSON.stringify(binding, null, 2), { flag: 'wx' });
const child = spawn(binary, ['--reference', reference, '--socket', socket, '--idle-seconds=300', '--external-gpu-lock'], { stdio: ['ignore', 'ignore', log] });
let childExit;
const exited = new Promise(resolve => child.once('exit', (code, signal) => { childExit = { code, signal }; resolve(childExit); }));
function waitForLog(pattern, timeoutMS) {
  return new Promise((resolve, reject) => {
    let watch, timer, settled = false;
    const finish = (failure, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer); watch?.close(); child.off('exit', onExit);
      failure ? reject(failure) : resolve(value);
    };
    const check = () => { const text = fs.readFileSync(logPath, 'utf8'); if (pattern.test(text)) finish(null, text); };
    const onExit = () => finish(Error(`Service exited before ${pattern}: ${JSON.stringify(childExit)}`));
    watch = fs.watch(logPath, check);
    timer = setTimeout(() => finish(Error(`Timed out waiting for ${pattern}`)), timeoutMS);
    child.once('exit', onExit); check();
  });
}
async function call(id, request, cancelAtAdmission = false) {
  const bytes = Buffer.from(JSON.stringify({ schema: 'wevisone-resident/v1', id, request }) + '\n');
  fs.writeFileSync(path.join(out, id + '.request.json'), bytes, { flag: 'wx' });
  const started = performance.now();
  const client = net.createConnection(socket);
  client.on('error', () => {});
  await new Promise((resolve, reject) => {
    client.once('connect', () => client.write(bytes, error => error ? reject(error) : resolve()));
    client.once('error', reject);
  });
  if (cancelAtAdmission) {
    await waitForLog(new RegExp(`WEVIS_OPERATION_BEGIN ${id}\\n`), 30000);
    client.destroy();
    fs.writeFileSync(path.join(out, id + '.cancelled.json'), JSON.stringify({ id, boundary: 'operation_begin', wallMS: performance.now() - started }), { flag: 'wx' });
    return null;
  }
  const raw = await new Promise((resolve, reject) => {
    const chunks = [];
    client.setTimeout(150000, () => client.destroy(Error(`${id} timed out`)));
    client.on('data', chunk => { chunks.push(chunk); if (chunk.includes(10)) { client.destroy(); resolve(Buffer.concat(chunks)); } });
    client.once('error', reject);
    client.once('end', () => reject(Error(`${id} ended before a reply`)));
  });
  fs.writeFileSync(path.join(out, id + '.response.json'), raw, { flag: 'wx' });
  const envelope = JSON.parse(raw);
  if (envelope.id !== id || envelope.ok !== true) throw Error(`${id}: ${JSON.stringify(envelope.error ?? envelope)}`);
  const response = envelope.result;
  console.log(JSON.stringify({ id, wallMS: performance.now() - started, response: response.result?.response,
    box: response.result?.box, found: response.result?.found, vision: response.runtime?.vision ?? response.vision,
    presence: response.primitive === 'presence' ? { present: response.result.p_present, absent: response.result.p_absent, residual: response.result.residual_mass } : undefined,
    timing: response.timing }));
  return { response, wallMS: performance.now() - started };
}
try {
  await waitForLog(/WEVIS_READY /, 15000);
  const base = { ...JSON.parse(fs.readFileSync(requestPath, 'utf8')), max_pixels: 524288, max_new_tokens: 64, exempt_coord_penalty: false };
  const baseline = JSON.parse(fs.readFileSync(baselinePath, 'utf8'));
  const cold = await call('cold', base), warm = await call('warm', base);
  const r = warm.response;
  const summary = { coldMS: cold.wallMS, warmMS: warm.wallMS,
    warmCacheHit: r.runtime.vision.prefix_kv_cache_hit,
    repeatTokensEqual: JSON.stringify(cold.response.tokens.ids) === JSON.stringify(r.tokens.ids),
    baselineResponseEqual: baseline.result.response === r.result.response,
    baselineBoxesEqual: JSON.stringify(baseline.result.boxes.map(x => x.bins_1000)) === JSON.stringify(r.result.boxes.map(x => x.bins_1000)),
    baselineResponse: baseline.result.response, residentResponse: r.result.response, cases: [] };
  fs.writeFileSync(path.join(out, 'progress.json'), JSON.stringify(summary, null, 2));
  if (planPath) {
    const plan = JSON.parse(fs.readFileSync(planPath, 'utf8'));
    fs.copyFileSync(planPath, path.join(out, 'plan.json'), fs.constants.COPYFILE_EXCL);
    for (const spec of plan) {
      const request = { ...JSON.parse(fs.readFileSync(spec.request_path, 'utf8')), ...spec.overrides };
      const result = await call(spec.id, request, spec.cancel_after_write === true);
      const row = { id: spec.id, cancelled: result === null };
      if (result) {
        row.wallMS = result.wallMS;
        if (spec.baseline_path) {
          const base = JSON.parse(fs.readFileSync(spec.baseline_path, 'utf8'));
          row.baselineResponseEqual = base.result.response === result.response.result.response;
          row.baselineBoxesEqual = JSON.stringify(base.result.boxes.map(b => b.bins_1000)) === JSON.stringify(result.response.result.boxes.map(b => b.bins_1000));
        }
        if (spec.expected_found !== undefined) row.foundMatches = spec.expected_found === result.response.result.found;
        if (spec.expected_presence !== undefined) {
          const p = result.response.result;
          row.presenceMatches = spec.expected_presence ? p.p_present > p.p_absent && p.p_present > p.residual_mass
            : p.p_absent > p.p_present && p.p_absent > p.residual_mass;
        }
      }
      summary.cases.push(row);
      fs.writeFileSync(path.join(out, 'progress.json'), JSON.stringify(summary, null, 2));
    }
  }
  fs.writeFileSync(path.join(out, 'comparison.json'), JSON.stringify(summary, null, 2), { flag: 'wx' });
  console.log(JSON.stringify(summary));
  const failures = [];
  for (const key of ['warmCacheHit', 'repeatTokensEqual', 'baselineResponseEqual', 'baselineBoxesEqual']) if (!summary[key]) failures.push(key);
  for (const row of summary.cases) for (const key of ['baselineResponseEqual', 'baselineBoxesEqual', 'foundMatches', 'presenceMatches']) if (row[key] === false) failures.push(`${row.id}:${key}`);
  if (failures.length) throw Error('Actual owner-image comparison failed: ' + failures.join(', '));
} finally {
  if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
  const ended = await exited;
  fs.closeSync(log);
  if (!fs.existsSync(socket)) fs.rmdirSync(scratch);
  if (ended.code !== 143) throw Error(`Service did not terminate cleanly: ${JSON.stringify(ended)}`);
}
