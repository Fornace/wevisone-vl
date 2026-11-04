#!/usr/bin/env node
// Observe a disconnected cold load using the actual producer and retained real request.
// The requested operation is expected to cancel during model digest, before inference.
import fs from 'node:fs';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';

const [binary, reference, requestPath, out] = process.argv.slice(2);
if (!out) throw new Error('load_cancel.mjs BINARY REFERENCE REQUEST OUTPUT_DIRECTORY');
process.umask(0o077);
fs.mkdirSync(out, { mode: 0o700 });
const scratch = path.join(process.env.HOME, 'works/scratch', `wevis-cancel-${process.pid}`);
fs.mkdirSync(scratch, { mode: 0o700 });
const socket = path.join(scratch, 's');
const logPath = path.join(out, 'service.log');
const log = fs.openSync(logPath, 'wx', 0o600);
const hash = p => createHash('sha256').update(fs.readFileSync(p)).digest('hex');
fs.writeFileSync(path.join(out, 'binding.json'), JSON.stringify({
  driverSHA256: hash(new URL(import.meta.url)), binary, binarySHA256: hash(binary),
  reference, referenceSHA256: hash(reference), requestPath, requestSHA256: hash(requestPath),
}, null, 2), { flag: 'wx' });
const child = spawn(binary, ['--reference', reference, '--socket', socket, '--idle-seconds=300', '--external-gpu-lock'], { stdio: ['ignore', 'ignore', log] });
let childExit, timer, watch;
const exited = new Promise(resolve => child.once('exit', (code, signal) => { childExit = { code, signal }; resolve(childExit); }));
let watchFailure;
const waitForFile = (filename, pattern, milliseconds) => new Promise((resolve, reject) => {
  // Darwin vnode notifications for appends are attached to the file itself, not
  // necessarily the containing directory. The log already exists before spawn.
  const check = () => {
    if (fs.existsSync(filename)) {
      const match = fs.readFileSync(filename, 'utf8').match(pattern);
      if (match) { clearTimeout(timer); watch.close(); child.off('exit', watchFailure); resolve(match); }
    }
  };
  watch = fs.watch(filename, check);
  timer = setTimeout(() => { watch.close(); child.off('exit', watchFailure); reject(Error('Timed out waiting for ' + pattern)); }, milliseconds);
  watchFailure = () => { clearTimeout(timer); watch.close(); reject(Error('Service exited early: ' + JSON.stringify(childExit))); };
  child.once('exit', watchFailure);
  check();
});
try {
  await waitForFile(logPath, /WEVIS_READY /, 15000);
  const request = JSON.parse(fs.readFileSync(requestPath, 'utf8'));
  const message = JSON.stringify({ schema: 'wevisone-resident/v1', id: 'cancel-real-load', request }) + '\n';
  const client = net.createConnection(socket);
  client.on('error', () => {}); // A shutdown after client cancellation is expected.
  await new Promise((resolve, reject) => { client.once('connect', () => client.write(message, err => err ? reject(err) : resolve())); client.once('error', reject); });
  await waitForFile(logPath, /WEVIS_LOAD_MODEL_BEGIN/, 30000);
  const began = performance.now();
  client.destroy();
  await waitForFile(logPath, /WEVIS_LOAD_CANCELLED/, 30000);
  const cancelMS = performance.now() - began;
  child.kill('SIGTERM');
  const ended = await Promise.race([exited, new Promise((_, reject) => setTimeout(() => reject(Error('Service did not join after cancel')), 10000))]);
  if (ended.code !== 143) throw Error('Unexpected exit after SIGTERM: ' + JSON.stringify(ended));
  if (fs.existsSync(socket)) throw Error('Owned service socket left behind');
  fs.writeFileSync(path.join(out, 'result.json'), JSON.stringify({ cancelledDuringModelLoad: true, cancelMS, ended }, null, 2), { flag: 'wx' });
  console.log(JSON.stringify({ cancelledDuringModelLoad: true, cancelMS, ended }));
} finally {
  if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
  await exited;
  fs.closeSync(log);
  if (!fs.existsSync(socket)) fs.rmdirSync(scratch);
}
