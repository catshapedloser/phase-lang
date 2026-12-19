// 8-Language Web Edge JSON Payload Parser + Policy Filter + Authenticated Digest Gateway
// Wave 30 (:45 Web/WASM/AI/ML) - JavaScript (Node.js / Bun)
// Uses exact 32-bit unsigned arithmetic (Math.imul + >>> 0) and safe 53-bit sum reduction.
"use strict";

function parseAndAuthReq(buf, start, len, passId) {
  const M1 = 668265261;
  const M2 = 374761393;
  const M3 = 73244475;

  let h0 = (1315423911 ^ Math.imul(passId, 131)) >>> 0;
  let h1 = (2654435761 ^ Math.imul(passId, 977)) >>> 0;

  let inStr = 0;
  let esc = 0;
  let depth = 0;
  let structCnt = 0;
  let braceOk = 1;

  let keyId = 0;
  let valState = 0;

  let id = 0;
  let uid = 0;
  let tier = 0;
  let latUs = 0;
  let bytesVal = 0;
  let okFlag = 0;

  const end = start + len;
  for (let pos = start; pos < end; pos++) {
    const ch = buf[pos];

    h0 = Math.imul((h0 ^ ch) >>> 0, M1) >>> 0;
    const mixTerm = ((ch << 5) ^ (h0 >>> 7)) >>> 0;
    h1 = Math.imul((h1 + mixTerm) >>> 0, M2) >>> 0;

    if (inStr === 1) {
      if (esc === 1) {
        esc = 0;
      } else if (ch === 92) {
        esc = 1;
      } else if (ch === 34) {
        inStr = 0;
      } else if (valState === 1) {
        if (ch === 105) keyId = 1;
        else if (ch === 117) keyId = 2;
        else if (ch === 116) keyId = 3;
        else if (ch === 108) keyId = 4;
        else if (ch === 98) keyId = 5;
        else if (ch === 111) keyId = 6;
        else keyId = 0;
        valState = 2;
      }
    } else {
      if (ch === 34) {
        inStr = 1;
        if (valState === 0) valState = 1;
      } else if (ch === 123) {
        depth += 1;
        structCnt += 1;
      } else if (ch === 125) {
        depth -= 1;
        structCnt += 1;
        if (depth < 0) braceOk = 0;
        valState = 0;
      } else if (ch === 58) {
        structCnt += 1;
        valState = 3;
      } else if (ch === 44) {
        structCnt += 1;
        valState = 0;
      } else if (valState === 3) {
        if (ch >= 48 && ch <= 57) {
          const d = ch - 48;
          if (keyId === 1) id = (id * 10 + d) & 1073741823;
          else if (keyId === 2) uid = (uid * 10 + d) & 1073741823;
          else if (keyId === 3) tier = (tier * 10 + d) & 1023;
          else if (keyId === 4) latUs = (latUs * 10 + d) & 1048575;
          else if (keyId === 5) bytesVal = (bytesVal * 10 + d) & 1048575;
        } else if (keyId === 6 && ch === 116) {
          okFlag = 1;
        }
      }
    }
  }

  if (depth !== 0) braceOk = 0;

  const bucket = (uid ^ (tier * 131)) & 1023;
  let slaLimit = 4000;
  if (tier === 0) slaLimit = 250;
  else if (tier === 1) slaLimit = 800;
  else if (tier === 2) slaLimit = 2000;
  const slaOk = latUs <= slaLimit ? 1 : 0;
  const bracePen = braceOk === 0 ? 1000 : 0;
  const anomaly = (bytesVal >>> 6) + (latUs >>> 4) + structCnt * 7 + bracePen;
  const policy = ((bucket << 4) ^ (slaOk << 2) ^ (okFlag << 1) ^ braceOk ^ anomaly) >>> 0;

  h0 = Math.imul((h0 ^ id ^ uid ^ policy) >>> 0, M1) >>> 0;
  h1 = Math.imul((h1 ^ latUs ^ bytesVal ^ structCnt) >>> 0, M2) >>> 0;
  h0 = (h0 ^ (h1 >>> 13)) >>> 0;
  h1 = Math.imul((h1 + h0) >>> 0, M3) >>> 0;
  h0 = (h0 ^ (h0 >>> 15) ^ h1) >>> 0;
  return h0;
}

function decLen(v) {
  if (v >= 100000) return 6;
  if (v >= 10000) return 5;
  if (v >= 1000) return 4;
  if (v >= 100) return 3;
  if (v >= 10) return 2;
  return 1;
}

function putDec(buf, pos, val) {
  const n = decLen(val);
  let v = val;
  for (let k = n - 1; k >= 0; k--) {
    buf[pos + k] = 48 + (v % 10);
    v = (v / 10) | 0;
  }
  return pos + n;
}

function writeAscii(buf, pos, s) {
  for (let i = 0; i < s.length; i++) {
    buf[pos + i] = s.charCodeAt(i);
  }
  return pos + s.length;
}

function fillCorpus(buf, nReqs, stride) {
  buf.fill(32);
  for (let r = 0; r < nReqs; r++) {
    let p = r * stride;
    const reqId = 1000 + r;
    const uid = 10000 + ((r * 4999) & 131071);
    const tier = (r >> 2) & 3;
    const latUs = 20 + ((r * 3571) & 4095);
    const pbytes = 64 + ((r * 1237) & 8191);
    const okVal = (r & 15) !== 15;
    const pathSel = (r >> 1) & 3;
    const hasEsc = (r & 3) === 0;

    p = writeAscii(buf, p, '{"id":');
    p = putDec(buf, p, reqId);
    p = writeAscii(buf, p, ',"uid":');
    p = putDec(buf, p, uid);
    p = writeAscii(buf, p, ',"tier":');
    p = putDec(buf, p, tier);
    p = writeAscii(buf, p, ',"lat_us":');
    p = putDec(buf, p, latUs);
    p = writeAscii(buf, p, ',"bytes":');
    p = putDec(buf, p, pbytes);
    p = writeAscii(buf, p, okVal ? ',"ok":true' : ',"ok":false');
    if (pathSel === 0) p = writeAscii(buf, p, ',"path":"/v1/infer/');
    else if (pathSel === 1) p = writeAscii(buf, p, ',"path":"/v1/score/');
    else if (pathSel === 2) p = writeAscii(buf, p, ',"path":"/v1/embed/');
    else p = writeAscii(buf, p, ',"path":"/v1/chat/');
    p = putDec(buf, p, reqId);
    writeAscii(buf, p, hasEsc ? '\\"ok"}' : '"}');
  }
}

function main() {
  const nReqs = 16384;
  const stride = 256;
  const passes = 20;
  const buf = new Uint8Array(nReqs * stride);
  const outMac = new Float64Array(nReqs);

  fillCorpus(buf, nReqs, stride);

  const t0 = performance.now();
  let total = 0;
  for (let p = 0; p < passes; p++) {
    for (let i = 0; i < nReqs; i++) {
      outMac[i] = parseAndAuthReq(buf, i * stride, stride, p);
    }
    for (let i = 0; i < nReqs; i++) {
      total += outMac[i];
    }
  }
  const ms = performance.now() - t0;
  const rps = (nReqs * passes) / (ms / 1000.0);
  console.log(`checksum=${total} ms=${ms.toFixed(3)} reqs_per_sec=${rps.toFixed(0)}`);
}

main();
