// Golden tests for parse.js (same file as test_golden.py).   node test_golden.js
'use strict';
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const P = require('./parse');

const fns = {stmt: P.parseStmt, cond: P.parseCond, expect: P.parseExpect, segment: P.parseSegment, turn: P.parseTurn};
const lines = fs.readFileSync(path.join(__dirname, 'golden', 'dsl.jsonl'), 'utf8').split('\n').filter(Boolean);
const ctx = JSON.parse(lines[0]).ctx;
let fails = 0;
for (const ln of lines.slice(1)) {
  const c = JSON.parse(ln);
  const r = fns[c.kind](c.src, ctx);
  const want = {};
  for (const k of ['ok', 'ast', 'error', 'at', 'line']) if (k in c) want[k] = c[k];
  try { assert.deepStrictEqual(r, want); } catch (e) {
    fails++;
    console.log(`FAIL ${c.src}\n  want ${JSON.stringify(want)}\n  got  ${JSON.stringify(r)}`);
  }
}
console.log(`${lines.length - 1 - fails}/${lines.length - 1} golden cases pass (JS)`);
process.exit(fails ? 1 : 0);
