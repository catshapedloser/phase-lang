"use strict";

function parseHttpJsonBatch(buf, start, len, batchId) {
  let batchAcc = 0;
  let st = 0;
  let methodId = 0;
  let routeId = 0;
  let pathSeg = 0;
  let pathId = 0;
  let hdrKind = 0;
  let contentLen = 0;
  let authTok = 0;
  let jsonKey = 0;
  let userId = 0;
  let latencyUs = 0;
  let statusCode = 0;
  let payloadBytes = 0;
  let reqSeq = 0;

  const end = start + len;
  for (let pos = start; pos < end; pos++) {
    const ch = buf[pos];
    if (st === 0) {
      if (ch !== 32) {
        if (ch === 71) {
          methodId = 1;
          st = 1;
        } else if (ch === 80) {
          st = 2;
        } else if (ch === 68) {
          methodId = 4;
          st = 1;
        }
      }
    } else if (st === 2) {
      methodId = ch === 79 ? 2 : 3;
      st = 1;
    } else if (st === 1) {
      if (ch === 32) {
        pathSeg = 0;
        st = 3;
      }
    } else if (st === 3) {
      if (ch === 32) {
        st = 5;
      } else if (ch === 47) {
        pathSeg += 1;
        st = 4;
      } else if (pathSeg === 4 && ch >= 48 && ch <= 57) {
        pathId = pathId * 10 + (ch - 48);
      }
    } else if (st === 4) {
      if (ch === 32) {
        st = 5;
      } else {
        if (pathSeg === 1) {
          if (ch === 104) routeId = 3;
          else if (ch === 109) routeId = 4;
          else if (ch === 118) routeId = 5;
        } else if (pathSeg === 3) {
          if (ch === 117) routeId = 1;
          else if (ch === 111) routeId = 2;
        } else if (pathSeg === 4 && ch >= 48 && ch <= 57) {
          pathId = ch - 48;
        }
        st = 3;
      }
    } else if (st === 5) {
      if (ch === 10) st = 6;
    } else if (st === 6) {
      if (ch === 10) {
        st = 9;
      } else if (ch !== 13) {
        if (ch === 67) hdrKind = 1;
        else if (ch === 88) hdrKind = 2;
        else hdrKind = 0;
        st = 7;
      }
    } else if (st === 7) {
      if (ch === 58) st = 8;
      else if (ch === 10) st = 6;
    } else if (st === 8) {
      if (ch >= 48 && ch <= 57) {
        if (hdrKind === 1) contentLen = contentLen * 10 + (ch - 48);
        else if (hdrKind === 2) authTok = authTok * 10 + (ch - 48);
      } else if (ch === 10) {
        st = 6;
      }
    } else if (st === 9) {
      if (ch === 123) st = 10;
    } else if (st === 10) {
      if (ch === 34) {
        st = 11;
      } else if (ch === 125) {
        const routeSig = (methodId * 131 + routeId * 977 + pathId * 37 + contentLen * 13 + authTok * 7) & 0x7fffffff;
        const bodySig = (userId * 53 + latencyUs * 193 + statusCode * 29 + payloadBytes * 11 + batchId * 17 + reqSeq * 23) & 0x7fffffff;
        batchAcc += (routeSig ^ bodySig) & 0x7fffffff;
        reqSeq += 1;
        methodId = 0; routeId = 0; pathSeg = 0; pathId = 0; hdrKind = 0; contentLen = 0; authTok = 0;
        jsonKey = 0; userId = 0; latencyUs = 0; statusCode = 0; payloadBytes = 0;
        st = 0;
      }
    } else if (st === 11) {
      if (ch === 117) jsonKey = 1;
      else if (ch === 108) jsonKey = 2;
      else if (ch === 115) jsonKey = 3;
      else if (ch === 112) jsonKey = 4;
      else jsonKey = 0;
      st = 12;
    } else if (st === 12) {
      if (ch === 58) st = 13;
    } else if (st === 13) {
      if (ch >= 48 && ch <= 57) {
        const d = ch - 48;
        if (jsonKey === 1) userId = userId * 10 + d;
        else if (jsonKey === 2) latencyUs = latencyUs * 10 + d;
        else if (jsonKey === 3) statusCode = statusCode * 10 + d;
        else if (jsonKey === 4) payloadBytes = payloadBytes * 10 + d;
      } else if (ch === 44) {
        st = 10;
      } else if (ch === 125) {
        const routeSig = (methodId * 131 + routeId * 977 + pathId * 37 + contentLen * 13 + authTok * 7) & 0x7fffffff;
        const bodySig = (userId * 53 + latencyUs * 193 + statusCode * 29 + payloadBytes * 11 + batchId * 17 + reqSeq * 23) & 0x7fffffff;
        batchAcc += (routeSig ^ bodySig) & 0x7fffffff;
        reqSeq += 1;
        methodId = 0; routeId = 0; pathSeg = 0; pathId = 0; hdrKind = 0; contentLen = 0; authTok = 0;
        jsonKey = 0; userId = 0; latencyUs = 0; statusCode = 0; payloadBytes = 0;
        st = 0;
      }
    }
  }
  return batchAcc;
}

function decLen(v) {
  if (v >= 100000) return 6;
  if (v >= 10000) return 5;
  if (v >= 1000) return 4;
  if (v >= 100) return 3;
  if (v >= 10) return 2;
  return 1;
}

function putStr(buf, pos, s) {
  for (let i = 0; i < s.length; i++) {
    buf[pos + i] = s.charCodeAt(i);
  }
  return pos + s.length;
}

function putDec(buf, pos, val) {
  const n = decLen(val);
  let v = val;
  for (let k = n - 1; k >= 0; k--) {
    buf[pos + k] = 48 + (v % 10);
    v = (v - (v % 10)) / 10;
  }
  return pos + n;
}

function fillCorpus(buf, nFrames, stride) {
  buf.fill(32);
  for (let f = 0; f < nFrames; f++) {
    let p = f * stride;
    const methodId = f & 3;
    if (methodId === 0) p = putStr(buf, p, "GET ");
    else if (methodId === 1) p = putStr(buf, p, "POST ");
    else if (methodId === 2) p = putStr(buf, p, "PUT ");
    else p = putStr(buf, p, "DELETE ");

    const routeSel = ((f >> 2) + (f >> 5)) & 7;
    const pathId = 1000 + ((f * 7919) & 65535);
    if (routeSel === 0 || routeSel === 1) {
      p = putStr(buf, p, "/api/v1/users/");
      p = putDec(buf, p, pathId);
    } else if (routeSel === 2 || routeSel === 3) {
      p = putStr(buf, p, "/api/v1/orders/");
      p = putDec(buf, p, pathId);
      p = putStr(buf, p, "/items");
    } else if (routeSel === 4) {
      p = putStr(buf, p, "/health");
    } else if (routeSel === 5) {
      p = putStr(buf, p, "/metrics");
    } else {
      p = putStr(buf, p, "/v2/infer");
    }

    p = putStr(buf, p, " HTTP/1.1\r\nContent-Length: ");
    const uid = 10000 + ((f * 4999) & 65535);
    const lat = 50 + ((f * 3571) & 4095);
    const stCode = 200 + ((f >> 3) & 3) * 100 + ((f >> 5) & 7);
    const pbytes = 64 + ((f * 1237) & 8191);
    const authTok = 100000 + ((f * 9973) & 524287);
    const bodyLen = 53 + decLen(uid) + decLen(lat) + decLen(stCode) + decLen(pbytes);

    p = putDec(buf, p, bodyLen);
    p = putStr(buf, p, "\r\nX-Auth: ");
    p = putDec(buf, p, authTok);
    p = putStr(buf, p, "\r\n\r\n{\"user_id\":");
    p = putDec(buf, p, uid);
    p = putStr(buf, p, ",\"latency_us\":");
    p = putDec(buf, p, lat);
    p = putStr(buf, p, ",\"status\":");
    p = putDec(buf, p, stCode);
    p = putStr(buf, p, ",\"payload_bytes\":");
    p = putDec(buf, p, pbytes);
    buf[p] = 125;
  }
}

const nBatches = 4096;
const stride = 192;
const nFrames = nBatches + 64;
const batchBytes = 64 * stride;
const buf = new Uint8Array(nFrames * stride);
const out = new Float64Array(nBatches);

fillCorpus(buf, nFrames, stride);
for (let b = 0; b < nBatches; b++) {
  out[b] = parseHttpJsonBatch(buf, b * stride, batchBytes, b);
}
let total = 0;
for (let i = 0; i < nBatches; i++) {
  total += out[i];
}
console.log(total);
