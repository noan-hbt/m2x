// M2X DSL v3 parser + validator, JS port of parse.py (same ASTs, same error messages; golden/dsl.jsonl).
// parseStmt / parseCond / parseExpect / parseSegment / parseTurn (src, ctx) -> {ok:true, ast} | {ok:false, error, at}
'use strict';
const fs = require('fs');
const path = require('path');

const catalog = JSON.parse(fs.readFileSync(path.join(__dirname, 'catalog.json'), 'utf8'));
const names = JSON.parse(fs.readFileSync(path.join(__dirname, 'names.json'), 'utf8'));

const VERBS = catalog.verbs, PRIMS = catalog.prims, FLAGS = catalog.flags, METRICS = catalog.metrics;
const ARG_METRICS = catalog.arg_metrics, CMPS = catalog.cmps, DIRS = catalog.dirs, SPOTS = catalog.spots;
const REF_CAPS = catalog.ref_caps, ACTION_KW = catalog.action_kw;
const SETS = {
  item: new Set(names.items), block: new Set(names.blocks), mob: new Set([...names.mobs, 'end_crystal']),
  entity: new Set(names.entities), biome: new Set(names.biomes),
  item_tag: new Set(Object.keys(names.item_tags)), block_tag: new Set(Object.keys(names.block_tags)),
};
const DUR_MULT = {s: 1, m: 60, h: 3600};
const union = (...xs) => { const s = new Set(); for (const x of xs) for (const v of x) s.add(v); return s; };
const has = (o, k) => o !== null && typeof o === 'object' && Object.prototype.hasOwnProperty.call(o, k);

class DslError extends Error {
  constructor(msg, at) { super(msg); this.msg = msg; this.at = at; }
}

// ---------------- lexer ----------------
const TOKEN_RES = [
  ['STRING', /"(?:[^"\\]|\\.)*"/y],
  ['EXPECT', /expect:/y],
  ['REF', /\$[a-z]\d+/y],
  ['PLACE', /@[a-z0-9_]+/y],
  ['ENTITY', /#[a-z_][a-z0-9_]*(?:\.[A-Za-z0-9_]+)?/y],
  ['DUR', /\d+[smh](?![a-z0-9_])/y],
  ['FLOAT', /-?\d+\.\d+/y],
  ['INT', /-?\d+/y],
  ['REL', /~(?:-?\d+)?/y],
  ['TAG', /tag:[a-z0-9_/]+/y],
  ['NAME', /[a-z_][a-z0-9_]*/y],
  ['P', /<=|>=|==|!=|[()[\]{},;=&|!<>+]/y],
];

function lex(src) {
  const toks = [];
  let i = 0;
  const ws = /\s+/y;
  while (i < src.length) {
    ws.lastIndex = i;
    const w = ws.exec(src);
    if (w) { i += w[0].length; continue; }
    let hit = null;
    for (const [typ, re] of TOKEN_RES) {
      re.lastIndex = i;
      const m = re.exec(src);
      if (m) { hit = [typ, m[0], i]; break; }
    }
    if (!hit) {
      const bad = src.slice(i).match(/^\S+/)[0];
      const hint = /[A-Z]/.test(bad) ? ' (ids are lowercase; player names go in #player.Name)' : '';
      throw new DslError(`unexpected '${bad}'${hint}`, i);
    }
    toks.push(hit);
    i += hit[1].length;
  }
  toks.push(['EOF', '', src.length]);
  return toks;
}

function unquote(v, at) {
  let out = '';
  for (let i = 1; i < v.length - 1; i++) {
    const ch = v[i];
    if (ch === '\\') {
      const nx = v[i + 1];
      if (nx !== '"' && nx !== '\\') throw new DslError('only \\" and \\\\ escapes are allowed in strings', at + i);
      out += nx;
      i++;
      continue;
    }
    out += ch;
  }
  return out;
}

// ---------------- suggestions ----------------
function lev(a, b) {
  const d = Array.from({length: b.length + 1}, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let prev = d[0]; d[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const t = d[j];
      d[j] = Math.min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] !== b[j - 1] ? 1 : 0));
      prev = t;
    }
  }
  return d[b.length];
}
function suggest(word, pool, k = 3) {
  const mx = Math.max(2, Math.floor(word.length / 3));
  const scored = [];
  for (const w of pool) {
    if (Math.abs(w.length - word.length) > mx + 3) continue;
    let d = lev(word, w);
    if (word.includes(w) || w.includes(word)) d = Math.min(d, 1 + Math.floor(Math.abs(w.length - word.length) / 4));
    if (d <= mx) scored.push([d, w.length, w]);
  }
  scored.sort((x, y) => x[0] - y[0] || x[1] - y[1] || (x[2] < y[2] ? -1 : x[2] > y[2] ? 1 : 0));
  return scored.slice(0, k).map(x => x[2]);
}
function unknown(kind, word, pool, at) {
  const s = suggest(word, pool);
  const hint = s.length ? ` (did you mean ${s.join(', ')}?)` : '';
  return new DslError(`unknown ${kind} '${word}'${hint}`, at);
}

// ---------------- parser ----------------
const isNameV = x => x !== null && typeof x === 'object' && has(x, 'name') && Object.keys(x).length === 1;
const isRef = (x, kinds) => x !== null && typeof x === 'object' && has(x, 'ref') && has(x, 'i') && kinds.includes(x.ref);
const isObj = x => x !== null && typeof x === 'object';

class Parser {
  constructor(src, ctx) {
    this.src = src; this.toks = lex(src); this.i = 0; this.ctx = ctx || {};
    this.palette = null; this.size = null;
  }
  peek(k = 0) { return this.toks[Math.min(this.i + k, this.toks.length - 1)]; }
  next() { return this.toks[this.i++]; }
  isP(v, k = 0) { const t = this.peek(k); return t[0] === 'P' && t[1] === v; }
  isName(v, k = 0) { const t = this.peek(k); return t[0] === 'NAME' && t[1] === v; }
  expectP(v) {
    const t = this.next();
    if (t[0] !== 'P' || t[1] !== v) throw new DslError(`expected '${v}' but got '${t[1] || 'end'}'`, t[2]);
    return t;
  }
  expectType(typ, what) {
    const t = this.next();
    if (t[0] !== typ) throw new DslError(`expected ${what} but got '${t[1] || 'end'}'`, t[2]);
    return t;
  }
  stopHere() {
    const t = this.peek();
    if (t[0] === 'EOF' || t[0] === 'EXPECT') return true;
    if (t[0] === 'P' && [';', ']', '}', ')'].includes(t[1])) return true;
    if (t[0] === 'NAME' && (t[1] === 'else' || (t[1] === 'until' && this.isP('(', 1)))) return true;
    return false;
  }
  done() {
    const t = this.peek();
    if (t[0] !== 'EOF') throw new DslError(`unexpected '${t[1]}' after the end of the statement`, t[2]);
  }

  // -------- statements --------
  stmt(seg = 'act') {
    const t = this.peek();
    if (t[0] !== 'NAME') throw new DslError(`expected a verb but got '${t[1] || 'end'}'`, t[2]);
    const v = t[1];
    if (v === 'seq' && this.isP('[', 1)) {
      if (seg !== 'act') throw new DslError('seq[...] is only allowed in <act> or a routine body', t[2]);
      this.next(); this.next();
      const body = [this.stmt(seg)];
      while (this.isP(';')) { this.next(); body.push(this.stmt(seg)); }
      this.expectP(']');
      return this.until({op: 'seq', body});
    }
    if (v === 'if' && this.isP('(', 1)) {
      if (seg !== 'act') throw new DslError('if(...) is only allowed in <act> or a routine body', t[2]);
      this.next(); this.next();
      const c = this.cond();
      this.expectP(')');
      const node = {op: 'if', cond: c, then: this.stmt(seg)};
      if (this.isName('else')) { this.next(); node.else = this.stmt(seg); }
      return node;
    }
    if (v === 'repeat' && this.isP('(', 1)) {
      if (seg !== 'act') throw new DslError('repeat(...) is only allowed in <act> or a routine body', t[2]);
      this.next(); this.next();
      const nt = this.expectType('INT', 'a repeat count');
      const n = parseInt(nt[1], 10);
      if (n < 1 || n > 1000) throw new DslError('repeat count must be 1..1000', nt[2]);
      this.expectP(')');
      return {op: 'repeat', n, body: this.stmt(seg)};
    }
    if (v === 'routine') {
      if (seg !== 'act') throw new DslError('routine is only allowed in <act> or a routine body', t[2]);
      this.next();
      const nt = this.expectType('NAME', 'a routine name');
      this.checkKnown('routines', 'routine', nt);
      return {op: 'routine', name: nt[1]};
    }
    if (v === 'blueprint') {
      if (seg !== 'meta') throw new DslError('blueprint definitions go in <meta>', t[2]);
      return this.blueprint();
    }
    let node = this.call(seg);
    if (seg === 'act') node = this.until(node);
    return node;
  }
  until(node) {
    if (this.isName('until') && this.isP('(', 1)) {
      this.next(); this.next();
      node.until = this.cond();
      this.expectP(')');
    }
    return node;
  }
  call(seg) {
    const t = this.next();
    const v = t[1];
    const table = seg === 'prim' ? PRIMS : VERBS;
    if (t[0] !== 'NAME' || !has(table, v)) {
      if (seg === 'prim' && has(VERBS, v)) throw new DslError(`'${v}' is not a blueprint primitive`, t[2]);
      if (seg !== 'prim' && has(PRIMS, v) && !has(VERBS, v))
        throw new DslError(`'${v}' is a blueprint primitive: use it inside blueprint NAME size=(x,y,z) { ... }`, t[2]);
      const pool = seg === 'prim' ? Object.keys(PRIMS) : Object.keys(VERBS).filter(k => VERBS[k].seg === seg);
      throw unknown(seg === 'prim' ? 'primitive' : 'verb', v, pool, t[2]);
    }
    let spec = table[v];
    if (seg !== 'prim' && spec.seg !== seg) {
      const where = {act: '<act>', q: '<q>', meta: '<meta>'}[spec.seg];
      const kind = {act: 'an action', q: 'a query', meta: 'a meta statement'}[spec.seg];
      throw new DslError(`'${v}' is ${kind}: write it in ${where}`, t[2]);
    }
    const args = {};
    if (spec.sub) {
      const st = this.next();
      if (st[0] !== 'NAME' || !has(spec.sub, st[1])) throw new DslError(`'${v}' needs one of: ${Object.keys(spec.sub).join(', ')}`, st[2]);
      args.cmd = st[1];
      spec = spec.sub[st[1]];
    }
    if (v === 'palette') return this.paletteCall(t);
    const posSpecs = spec.args;
    const kwSpecs = Object.assign({}, spec.kw, seg === 'act' ? ACTION_KW : {});
    let k = 0;
    while (!this.stopHere()) {
      const tk = this.peek();
      if (tk[0] === 'NAME' && this.isP('=', 1)) {
        const key = tk[1];
        if (!has(kwSpecs, key)) {
          const opts = Object.keys(kwSpecs).join(', ') || 'none';
          throw new DslError(`'${v}' has no option '${key}' (options: ${opts})`, tk[2]);
        }
        if (has(args, key)) throw new DslError(`option '${key}' given twice`, tk[2]);
        this.next(); this.next();
        args[key] = this.typed(kwSpecs[key], v, key);
        continue;
      }
      if (k >= posSpecs.length) throw new DslError(`too many arguments for '${v}' at '${tk[1]}'`, tk[2]);
      const a = posSpecs[k];
      if (has(args, a.name)) throw new DslError(`'${a.name}' given twice`, tk[2]);
      args[a.name] = this.typed(a.type, v, a.name);
      k++;
    }
    const missing = posSpecs.filter(a => !has(args, a.name));
    if (missing.length) {
      const a = missing[0];
      throw new DslError(`'${v}' is missing <${a.name}> (${a.type})`, this.peek()[2]);
    }
    for (const key of spec.req_kw || []) if (!has(args, key)) throw new DslError(`'${v}' needs ${key}=`, this.peek()[2]);
    const node = {op: seg === 'prim' ? 'prim' : 'call', verb: v, args};
    if (seg === 'prim') this.checkPrim(node, t);
    return node;
  }
  paletteCall(t) {
    const args = {};
    while (!this.stopHere()) {
      const kt = this.expectType('NAME', 'KEY=block');
      if (!/^[a-z]$/.test(kt[1])) throw new DslError(`palette keys are single letters a-z, got '${kt[1]}'`, kt[2]);
      this.expectP('=');
      if (has(args, kt[1])) throw new DslError(`palette key '${kt[1]}' given twice`, kt[2]);
      args[kt[1]] = this.typed('block', 'palette', kt[1]);
      this.palette[kt[1]] = args[kt[1]];
    }
    if (!Object.keys(args).length) throw new DslError('palette needs KEY=block pairs', t[2]);
    return {op: 'prim', verb: 'palette', args};
  }
  blueprint() {
    this.next();
    const nt = this.expectType('NAME', 'a blueprint name');
    const st = this.peek();
    if (!(this.isName('size') && this.isP('=', 1))) throw new DslError('blueprint needs size=(x,y,z) after the name', st[2]);
    this.next(); this.next();
    const size = this.value();
    if (!has(size, 'pos') || size.pos.some(c => typeof c !== 'number' || c < 1 || c > 64))
      throw new DslError('size must be (x,y,z) with integers 1..64', st[2]);
    this.size = size.pos;
    this.palette = {};
    this.expectP('{');
    const body = [this.call('prim')];
    while (this.isP(';')) { this.next(); body.push(this.call('prim')); }
    this.expectP('}');
    this.palette = null;
    const sz = this.size;
    this.size = null;
    return {op: 'blueprint', name: nt[1], size: sz, body};
  }
  checkPrim(node, t) {
    const [sx, sy, sz] = this.size;
    const a = node.args;
    const inside = (p, at) => {
      const ms = [sx, sy, sz];
      for (let k = 0; k < 3; k++) {
        const c = p[k];
        if (typeof c !== 'number') throw new DslError('blueprint coordinates are local integers (no ~)', at);
        if (c < 0 || c >= ms[k]) throw new DslError(`${'xyz'[k]}=${c} is outside the blueprint size ${sx}x${sy}x${sz}`, at);
      }
    };
    for (const val of Object.values(a)) {
      if (has(val, 'pos')) inside(val.pos, t[2]);
      if (has(val, 'box')) for (const p of val.box) inside(p.pos, t[2]);
    }
    if (node.verb === 'floor') {
      const b = a.box.box;
      if (b[0].pos[1] !== b[1].pos[1]) throw new DslError('floor needs a box of a single height (same y)', t[2]);
    }
    if (node.verb === 'layer') {
      const y = a.y;
      if (y < 0 || y >= sy) throw new DslError(`layer y=${y} is outside the blueprint height ${sy}`, t[2]);
      const rows = a.rows.list;
      if (rows.length !== sz) throw new DslError(`layer needs ${sz} rows (z size), got ${rows.length}`, t[2]);
      for (const r of rows) {
        const s = r.text;
        if (s.length !== sx) throw new DslError(`layer row '${s}' must be ${sx} chars (x size)`, t[2]);
        for (const ch of s)
          if (!'._'.includes(ch) && !has(this.palette, ch))
            throw new DslError(`layer char '${ch}' is not a palette key (use . for air, _ to keep)`, t[2]);
      }
    }
    if (node.verb === 'wall' && a.from.pos[1] !== a.to.pos[1])
      throw new DslError('wall: from and to must have the same y (h gives the height)', t[2]);
    if ((node.verb === 'wall' || node.verb === 'pillar') && a.h < 1) throw new DslError('h must be >= 1', t[2]);
  }

  // -------- values --------
  value() {
    const t = this.next();
    const [typ, v, at] = t;
    if (typ === 'STRING') return {text: unquote(v, at)};
    if (typ === 'REF') {
      const kind = v[1], i = parseInt(v.slice(2), 10);
      if (!has(REF_CAPS, kind)) throw new DslError(`unknown reference '${v}' (refs are $b blocks, $e entities, $c chests)`, at);
      let limit = has(this.ctx, 'refs') ? ((this.ctx.refs || {})[kind] || 0) : REF_CAPS[kind];
      if (i >= Math.min(limit, REF_CAPS[kind])) {
        const hv = limit ? `$${kind}0..$${kind}${limit - 1}` : `no $${kind} refs`;
        throw new DslError(`'${v}' is not on the sheet (${hv})`, at);
      }
      return {ref: kind, i};
    }
    if (typ === 'PLACE') {
      this.checkKnown('places', 'place', [typ, v.slice(1), at], v);
      return {place: v.slice(1)};
    }
    if (typ === 'ENTITY') {
      const body = v.slice(1);
      const dot = body.indexOf('.');
      const kind = dot < 0 ? body : body.slice(0, dot);
      const ref = dot < 0 ? '' : body.slice(dot + 1);
      if (kind !== 'player' && !SETS.entity.has(kind)) throw unknown('entity', kind, union(SETS.entity, ['player']), at);
      if (kind === 'player' && !ref) throw new DslError('#player needs a name: #player.Name', at);
      if (kind === 'player' && has(this.ctx, 'players') && !this.ctx.players.includes(ref)) throw unknown('player', ref, this.ctx.players, at);
      return ref ? {entity: kind, ref} : {entity: kind};
    }
    if (typ === 'INT') return parseInt(v, 10);
    if (typ === 'FLOAT') { const f = parseFloat(v); return Number.isInteger(f) ? new FloatBox(f) : f; }
    if (typ === 'DUR') return {dur: parseInt(v.slice(0, -1), 10) * DUR_MULT[v[v.length - 1]]};
    if (typ === 'TAG') return {tag: v.slice(4)};
    if (typ === 'NAME') return {name: v};
    if (typ === 'P' && v === '(') {
      if (this.isP('(')) {
        const p1 = this.posAfterOpen(this.next());
        this.expectP(',');
        const p2 = this.posAfterOpen(this.expectP('('));
        this.expectP(')');
        return {box: [p1, p2]};
      }
      return this.posAfterOpen(t);
    }
    if (typ === 'P' && v === '[') {
      const items = [this.value()];
      while (this.isP(',')) { this.next(); items.push(this.value()); }
      this.expectP(']');
      return {list: items.map(unbox)};
    }
    throw new DslError(`expected a value but got '${v || 'end'}'`, at);
  }
  posAfterOpen(t) {
    const cs = [];
    for (let k = 0; k < 3; k++) {
      if (k) this.expectP(',');
      const ct = this.next();
      if (ct[0] === 'INT') cs.push(parseInt(ct[1], 10));
      else if (ct[0] === 'REL') cs.push(ct[1]);
      else throw new DslError(`expected a coordinate (integer or ~) but got '${ct[1] || 'end'}'`, ct[2]);
    }
    this.expectP(')');
    return {pos: cs};
  }
  checkKnown(key, kind, t, shown) {
    if (has(this.ctx, key) && !this.ctx[key].includes(t[1])) {
      const known = this.ctx[key];
      const s = suggest(t[1], known);
      const hint = s.length ? ` (known: ${s.join(', ')})` : (known.length ? ` (known: ${known.slice(0, 5).join(', ')})` : ` (no ${key} yet)`);
      throw new DslError(`unknown ${kind} '${shown || t[1]}'${hint}`, t[2]);
    }
  }
  typed(typ, verb, argname) {
    const t = this.peek();
    const at = t[2];
    if (typ === 'stmt') return this.stmt('act');
    if (typ === 'cond') return this.cond();
    if (isObj(typ)) {
      const nt = this.next();
      if (nt[0] !== 'NAME' || !typ.enum.includes(nt[1])) throw new DslError(`${argname} must be one of: ${typ.enum.join(', ')}`, at);
      return {name: nt[1]};
    }
    const raw = this.value();
    const isFloat = raw instanceof FloatBox || (typeof raw === 'number' && !Number.isInteger(raw));
    const val = unbox(raw);
    const bad = () => new DslError(`${verb} <${argname}> must be ${typ} (${catalog.types[typ]}), got '${t[1]}'`, at);
    const checkItem = x => {
      if (isNameV(x)) { if (!SETS.item.has(x.name)) throw unknown('item', x.name, SETS.item, at); return true; }
      if (has(x, 'tag')) { if (!SETS.item_tag.has(x.tag)) throw unknown('item tag', x.tag, SETS.item_tag, at); return true; }
      return false;
    };
    const checkBlock = x => {
      if (isNameV(x)) { if (!SETS.block.has(x.name)) throw unknown('block', x.name, SETS.block, at); return true; }
      if (has(x, 'tag')) { if (!SETS.block_tag.has(x.tag)) throw unknown('block tag', x.tag, SETS.block_tag, at); return true; }
      return false;
    };
    const isEntity = x => has(x, 'entity');
    switch (typ) {
      case 'item': if (checkItem(val)) return val; break;
      case 'block': if (checkBlock(val)) return val; break;
      case 'blockref': if (isRef(val, 'b') || checkBlock(val)) return val; break;
      case 'pblock':
        if (isNameV(val) && this.palette !== null && has(this.palette, val.name)) return val;
        if (checkBlock(val)) return val;
        break;
      case 'mob':
        if (isNameV(val)) { if (!SETS.mob.has(val.name)) throw unknown('mob', val.name, SETS.mob, at); return val; }
        if (isEntity(val) || isRef(val, 'e')) return val;
        break;
      case 'entity': if (isEntity(val) || isRef(val, 'e')) return val; break;
      case 'chest': if (isRef(val, 'cb') || has(val, 'place') || has(val, 'pos')) return val; break;
      case 'target':
        if (has(val, 'pos') || has(val, 'place') || has(val, 'entity') || has(val, 'ref')) return val;
        if (isNameV(val)) {
          const n = val.name;
          if (SETS.block.has(n) || SETS.item.has(n) || SETS.mob.has(n) || SPOTS.includes(n)) return val;
          throw unknown('target', n, union(SETS.block, SETS.item, SETS.mob, SPOTS), at);
        }
        if (has(val, 'tag')) {
          if (SETS.block_tag.has(val.tag) || SETS.item_tag.has(val.tag)) return val;
          throw unknown('tag', val.tag, union(SETS.block_tag, SETS.item_tag), at);
        }
        break;
      case 'pos': if (has(val, 'pos')) return val; break;
      case 'box': if (has(val, 'box')) return val; break;
      case 'posset':
        if (has(val, 'pos') || has(val, 'box') || isRef(val, 'b')) return val;
        if (isNameV(val) && SPOTS.includes(val.name)) return val;
        if (has(val, 'list') && val.list.every(x => has(x, 'pos'))) return val;
        break;
      case 'dir': if (isNameV(val) && DIRS.includes(val.name)) return val; break;
      case 'axis': if (isNameV(val) && ['x', 'z'].includes(val.name)) return val; break;
      case 'roofstyle': if (isNameV(val) && ['flat', 'gable', 'hip'].includes(val.name)) return val; break;
      case 'int': if (typeof val === 'number' && !isFloat) return val; break;
      case 'num': if (typeof val === 'number') return raw; break;
      case 'duration': if (has(val, 'dur')) return val; break;
      case 'text': if (has(val, 'text')) return val; break;
      case 'query': if (has(val, 'text') || isNameV(val)) return val; break;
      case 'name': if (isNameV(val)) return val; break;
      case 'plan':
        if (isNameV(val)) { this.checkKnown('blueprints', 'blueprint', [null, val.name, at]); return val; }
        break;
      case 'prefer':
        if (isNameV(val) && (val.name === 'unexplored' || SETS.biome.has(val.name) || SETS.block.has(val.name))) return val;
        if (has(val, 'tag') && SETS.block_tag.has(val.tag)) return val;
        if (isNameV(val)) throw unknown('biome or block', val.name, union(SETS.biome, SETS.block, ['unexplored']), at);
        break;
      case 'item_list':
        if (has(val, 'list')) { for (const x of val.list) if (!checkItem(x)) throw bad(); return val; }
        if (checkItem(val)) return val;
        break;
      case 'rows': if (has(val, 'list') && val.list.every(x => has(x, 'text'))) return val; break;
      default: throw new DslError(`internal: unknown type ${typ}`, at);
    }
    throw bad();
  }

  // -------- conditions --------
  cond() {
    const parts = [this.condAnd()];
    while (this.isP('|')) { this.next(); parts.push(this.condAnd()); }
    return parts.length === 1 ? parts[0] : {or: parts};
  }
  condAnd() {
    const parts = [this.condUnary()];
    while (this.isP('&')) { this.next(); parts.push(this.condUnary()); }
    return parts.length === 1 ? parts[0] : {and: parts};
  }
  condUnary() {
    const t = this.peek();
    if (this.isP('!')) { this.next(); return {not: this.condUnary()}; }
    if (this.isP('(')) { this.next(); const c = this.cond(); this.expectP(')'); return c; }
    if (t[0] !== 'NAME') throw new DslError(`expected a condition but got '${t[1] || 'end'}'`, t[2]);
    this.next();
    const n = t[1];
    if (FLAGS.includes(n)) return {flag: n};
    let node;
    if (METRICS.includes(n)) node = {metric: n};
    else if (has(ARG_METRICS, n)) {
      this.expectP('(');
      node = {metric: n, arg: this.typed(ARG_METRICS[n], n, 'arg')};
      this.expectP(')');
    } else throw unknown('condition', n, [...FLAGS, ...METRICS, ...Object.keys(ARG_METRICS)], t[2]);
    const ct = this.next();
    if (ct[0] !== 'P' || !CMPS.includes(ct[1]))
      throw new DslError(`expected a comparison (< <= > >= == !=) after '${n}' but got '${ct[1] || 'end'}'`, ct[2]);
    node.cmp = ct[1];
    let rel = false;
    let vt = this.next();
    if (vt[0] === 'P' && vt[1] === '+') {
      rel = true;
      vt = this.next();
      if (!['INT', 'FLOAT'].includes(vt[0]) || vt[1].startsWith('-'))
        throw new DslError(`expected a number after '+' but got '${vt[1] || 'end'}'`, vt[2]);
    }
    let num;
    if (vt[0] === 'REL') {
      rel = true;
      if (vt[1] === '~') throw new DslError("'~' needs a number here (~-4 = at most 4 less than at the start)", vt[2]);
      num = parseInt(vt[1].slice(1), 10);
    } else if (vt[0] === 'INT') num = parseInt(vt[1], 10);
    else if (vt[0] === 'FLOAT') num = parseFloat(vt[1]);
    else throw new DslError(`expected a number after '${ct[1]}' but got '${vt[1] || 'end'}'`, vt[2]);
    node.value = num;
    if (rel) node.rel = true;
    return node;
  }
  expectation() {
    const conds = [this.cond()];
    while (this.isP(',')) { this.next(); conds.push(this.cond()); }
    const t = this.next();
    if (t[0] !== 'NAME' || t[1] !== 'in') throw new DslError(`expected ', <condition>' or 'in <duration>' but got '${t[1] || 'end'}'`, t[2]);
    const d = this.expectType('DUR', 'a duration (30s, 2m)');
    return {conds, within: parseInt(d[1].slice(0, -1), 10) * DUR_MULT[d[1][d[1].length - 1]]};
  }
}

// FLOAT tokens like "2.0" must stay non-int for type checks (int vs num) even though JS has one number type.
class FloatBox { constructor(v) { this.v = v; } }
const unbox = x => (x instanceof FloatBox ? x.v : x);

// ---------------- entry points ----------------
function run(fn, src, ctx) {
  try {
    const p = new Parser(src, ctx);
    const ast = fn(p);
    p.done();
    return {ok: true, ast: deepUnbox(ast)};
  } catch (e) {
    if (e instanceof DslError) return {ok: false, error: e.msg, at: e.at};
    throw e;
  }
}
function deepUnbox(x) {
  if (x instanceof FloatBox) return x.v;
  if (Array.isArray(x)) return x.map(deepUnbox);
  if (isObj(x)) { for (const k of Object.keys(x)) x[k] = deepUnbox(x[k]); }
  return x;
}

const parseStmt = (src, ctx, seg = 'act') => run(p => p.stmt(seg), src, ctx);
const parseCond = (src, ctx) => run(p => p.cond(), src, ctx);
const parseExpect = (src, ctx) => run(p => p.expectation(), src, ctx);

function act(p) {
  const stmt = p.stmt('act');
  const t = p.peek();
  if (t[0] !== 'EXPECT') {
    if (t[0] === 'EOF') throw new DslError("missing 'expect: <cond>, ... in <duration>' (every <act> needs one)", t[2]);
    throw new DslError(`unexpected '${t[1]}' (statements end before 'expect:')`, t[2]);
  }
  p.next();
  return {seg: 'act', stmt, expect: p.expectation()};
}

const SEG_RE = /^(<think>|<act>|<q>|<meta>|<say>|<say @([A-Za-z0-9_]{1,16})>|<eot>)([\s\S]*)$/;

function parseSegment(line, ctx) {
  line = line.replace(/[\r\n]+$/, '');
  const m = SEG_RE.exec(line);
  if (!m) return {ok: false, error: 'a line must start with <think>, <act>, <q>, <meta>, <say> or <eot>', at: 0};
  const tag = m[1], who = m[2], rest = m[3];
  const off = tag.length;
  if (tag === '<eot>') {
    if (rest.trim()) return {ok: false, error: 'nothing may follow <eot>', at: off};
    return {ok: true, ast: {seg: 'eot'}};
  }
  if (tag === '<think>' || tag.startsWith('<say')) {
    const text = pyStrip(rest);
    if (!text) return {ok: false, error: `${tag} needs text`, at: off};
    if (tag === '<think>') return {ok: true, ast: {seg: 'think', text}};
    if (who && ctx && has(ctx, 'players') && !ctx.players.includes(who)) return {ok: false, error: `unknown player '${who}'`, at: 5};
    const ast = {seg: 'say', text};
    if (who) ast.to = who;
    return {ok: true, ast};
  }
  let r;
  if (tag === '<act>') r = run(act, rest, ctx);
  else if (tag === '<q>') r = run(p => ({seg: 'q', stmt: p.call('q')}), rest, ctx);
  else r = run(p => ({seg: 'meta', stmt: p.stmt('meta')}), rest, ctx);
  if (!r.ok) r.at += off;
  return r;
}
const pyStrip = s => s.replace(/^\s+|\s+$/g, '');

function applyMeta(ctx, stmt) {
  if (stmt.op === 'blueprint') {
    ctx.blueprints = ctx.blueprints || [];
    if (!ctx.blueprints.includes(stmt.name)) ctx.blueprints = [...ctx.blueprints, stmt.name];
  } else if (stmt.verb === 'mark' || stmt.verb === 'save_routine') {
    const key = stmt.verb === 'mark' ? 'places' : 'routines';
    const name = stmt.args.name.name;
    if (has(ctx, key) && !ctx[key].includes(name)) ctx[key] = [...ctx[key], name];
  }
}

const TURN_ORDER = {think: 0, meta: 1, say: 1, act: 2, q: 2, eot: 3};
function parseTurn(text, ctx) {
  ctx = JSON.parse(JSON.stringify(ctx || {}));
  const out = [];
  let think = 0, ms = 0, aq = 0, stage = 0;
  const lines = text.split('\n').filter(l => l.trim());
  for (let li = 0; li < lines.length; li++) {
    const r = parseSegment(lines[li], ctx);
    if (!r.ok) { r.line = li; return r; }
    const seg = r.ast.seg;
    const st = TURN_ORDER[seg];
    if (st < stage) return {ok: false, error: `<${seg}> cannot come after <${out[out.length - 1].seg}> (order: think, meta/say, act/q, eot)`, at: 0, line: li};
    stage = st;
    if (seg === 'think') { if (++think > 2) return {ok: false, error: 'at most 2 <think> lines', at: 0, line: li}; }
    else if (seg === 'meta' || seg === 'say') {
      if (++ms > 4) return {ok: false, error: 'at most 4 <meta>/<say> lines', at: 0, line: li};
      if (seg === 'meta') applyMeta(ctx, r.ast.stmt);
    } else if (seg === 'act' || seg === 'q') {
      if (++aq > 1) return {ok: false, error: 'one <act> or <q> per turn', at: 0, line: li};
    }
    out.push(r.ast);
    if (seg === 'eot') {
      if (li !== lines.length - 1) return {ok: false, error: 'nothing may follow <eot>', at: 0, line: li + 1};
      return {ok: true, ast: out};
    }
  }
  return {ok: false, error: 'a turn must end with <eot>', at: 0, line: lines.length};
}

module.exports = {parseStmt, parseCond, parseExpect, parseSegment, parseTurn, applyMeta, lex, suggest, catalog, names, DslError};

if (require.main === module) {
  // JSONL in/out, same protocol as parse.py
  const fns = {stmt: parseStmt, cond: parseCond, expect: parseExpect, segment: parseSegment, turn: parseTurn};
  const rl = require('readline').createInterface({input: process.stdin});
  rl.on('line', line => {
    if (!line.trim()) return;
    const req = JSON.parse(line);
    let r;
    try { r = fns[req.kind || 'stmt'](req.src, req.ctx); } catch (e) { r = {crash: String((e && e.stack) || e).split('\n').slice(0, 3).join(' | ')}; }
    process.stdout.write(JSON.stringify(r) + '\n');
  });
}
