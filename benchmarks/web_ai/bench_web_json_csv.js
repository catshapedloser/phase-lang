'use strict';

function scanJsonCsvStructural(buf) {
  let inStr = 0;
  let escaped = 0;
  let structuralCount = 0;
  let lineCount = 0;
  let quoteCount = 0;
  // FNV-1a 64-bit offset basis 0xcbf29ce484222325 split into 32-bit halves
  let hHi = 0xcbf29ce4 >>> 0;
  let hLo = 0x84222325 >>> 0;
  const n = buf.length;

  for (let i = 0; i < n; i++) {
    const b = buf[i];
    if (inStr !== 0) {
      if (escaped !== 0) {
        escaped = 0;
      } else if (b === 92) {
        escaped = 1;
      } else if (b === 34) {
        inStr = 0;
        quoteCount += 1;
        const xLo = (hLo ^ (i & 0xff)) >>> 0;
        const prodLo = xLo * 435;
        hHi = (Math.imul(hHi, 435) + (xLo << 8) + Math.floor(prodLo / 4294967296)) >>> 0;
        hLo = prodLo >>> 0;
      }
    } else {
      if (b === 34) {
        inStr = 1;
        quoteCount += 1;
      } else if (b === 123 || b === 125 || b === 91 || b === 93 || b === 58 || b === 44) {
        structuralCount += 1;
        const xLo = (hLo ^ b) >>> 0;
        const prodLo = xLo * 435;
        hHi = (Math.imul(hHi, 435) + (xLo << 8) + Math.floor(prodLo / 4294967296)) >>> 0;
        hLo = prodLo >>> 0;
      } else if (b === 10) {
        lineCount += 1;
        structuralCount += 1;
        const xLo = (hLo ^ 10) >>> 0;
        const prodLo = xLo * 435;
        hHi = (Math.imul(hHi, 435) + (xLo << 8) + Math.floor(prodLo / 4294967296)) >>> 0;
        hLo = prodLo >>> 0;
      }
    }
  }
  return (hLo & 0x3fffffff) + structuralCount + quoteCount + lineCount;
}

function main() {
  const n = 33554432;
  const buf = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const m = i & 63;
    let v;
    if (m === 0) v = 123;
    else if (m === 1) v = 34;
    else if (m === 2) v = 105;
    else if (m === 3) v = 100;
    else if (m === 4) v = 34;
    else if (m === 5) v = 58;
    else if (m === 10) v = 44;
    else if (m === 11) v = 34;
    else if (m === 12) v = 107;
    else if (m === 13) v = 34;
    else if (m === 14) v = 58;
    else if (m === 15) v = 34;
    else if (m === 19) v = 92;
    else if (m === 20) v = 34;
    else if (m === 23) v = 34;
    else if (m === 24) v = 44;
    else if (m === 25) v = 34;
    else if (m === 29) v = 34;
    else if (m === 30) v = 58;
    else if (m === 31) v = 34;
    else if (m === 33) v = 44;
    else if (m === 35) v = 44;
    else if (m === 37) v = 34;
    else if (m === 38) v = 44;
    else if (m === 45) v = 91;
    else if (m === 47) v = 44;
    else if (m === 49) v = 44;
    else if (m === 51) v = 93;
    else if (m === 52) v = 44;
    else if (m === 56) v = 58;
    else if (m === 62) v = 125;
    else if (m === 63) v = 10;
    else v = 97 + (m % 26);
    buf[i] = v;
  }
  console.log(scanJsonCsvStructural(buf).toString());
}

main();
