// Blueprints (dsl/SPEC.md §4): primitive list -> ordered cells, and local -> world rotation.
// Port of sim/src/build.rs; keep both in sync.
const D = require('./data')

const facingId = s => ({ east: 1, south: 2, west: 3 })[s] ?? 0

function toWorld ([x, y, z], size, at, facing) {
  const [sx, , sz] = size
  const [wx, wz] = facing === 2 ? [sx - 1 - x, sz - 1 - z] : facing === 1 ? [sz - 1 - z, x] : facing === 3 ? [z, sx - 1 - x] : [x, z]
  return [at[0] + wx, at[1] + y, at[2] + wz]
}

const abs3 = p => p.pos.map(c => typeof c === 'number' ? c : (c === '~' ? 0 : parseInt(c.slice(1), 10)))
const nameOf = v => v && (v.name ?? (typeof v === 'string' ? v : null))
const num = (v, d) => typeof v === 'number' ? v : d

function compile (size, body) {
  const pal = new Map()
  const g = new Map()   // key "y,z,x" -> block
  const key = (x, y, z) => `${y},${z},${x}`
  const put = (x, y, z, b) => {
    if (x >= 0 && x < size[0] && y >= 0 && y < size[1] && z >= 0 && z < size[2]) g.set(key(x, y, z), b)
  }
  const blk = v => {
    const n = nameOf(v)
    if (!n) throw new Error('missing block')
    if (pal.has(n)) return pal.get(n)
    if (!D.blocks.has(n)) throw new Error(`unknown block ${n}`)
    return n
  }
  const bx = v => {
    if (!v || !v.box) throw new Error('missing box')
    const [a, b] = v.box.map(abs3)
    return [[0, 1, 2].map(k => Math.min(a[k], b[k])), [0, 1, 2].map(k => Math.max(a[k], b[k]))]
  }
  const pos = v => { if (!v || !v.pos) throw new Error('missing pos'); return abs3(v) }
  for (const p of body) {
    const a = p.args || {}
    switch (p.verb) {
      case 'palette':
        for (const [k, v] of Object.entries(a)) {
          const n = nameOf(v)
          if (!D.blocks.has(n)) throw new Error(`unknown block ${n}`)
          pal.set(k, n)
        }
        break
      case 'fill': case 'floor': case 'window': case 'clear': case 'hollow': {
        const [lo, hi] = bx(a.box)
        const b = p.verb === 'clear' ? 'air' : blk(a.block)
        for (let y = lo[1]; y <= hi[1]; y++) for (let z = lo[2]; z <= hi[2]; z++) for (let x = lo[0]; x <= hi[0]; x++) {
          const shell = x === lo[0] || x === hi[0] || y === lo[1] || y === hi[1] || z === lo[2] || z === hi[2]
          put(x, y, z, p.verb !== 'hollow' || shell ? b : 'air')
        }
        break
      }
      case 'wall': {
        const b = blk(a.block); const f = pos(a.from); const t = pos(a.to); const h = num(a.h, 1)
        const n = Math.max(Math.abs(t[0] - f[0]), Math.abs(t[2] - f[2]))
        for (let i = 0; i <= n; i++) {
          const x = n === 0 ? f[0] : f[0] + Math.trunc((t[0] - f[0]) * i / n)
          const z = n === 0 ? f[2] : f[2] + Math.trunc((t[2] - f[2]) * i / n)
          for (let y = f[1]; y < f[1] + h; y++) put(x, y, z, b)
        }
        break
      }
      case 'pillar': {
        const b = blk(a.block); const at = pos(a.at)
        for (let y = at[1]; y < at[1] + num(a.h, 1); y++) put(at[0], y, at[2], b)
        break
      }
      case 'door': {
        const b = blk(a.block); const at = pos(a.at)
        put(at[0], at[1], at[2], b); put(at[0], at[1] + 1, at[2], b)
        break
      }
      case 'stairs': {
        const b = blk(a.block); const f = pos(a.from); const t = pos(a.to)
        const steps = Math.max(Math.abs(t[1] - f[1]), 1)
        const [sx, sy, sz] = [Math.sign(t[0] - f[0]), Math.sign(t[1] - f[1]), Math.sign(t[2] - f[2])]
        for (let i = 0; i <= steps; i++) put(f[0] + sx * i, f[1] + sy * i, f[2] + sz * i, b)
        break
      }
      case 'layer': {
        const y = num(a.y, 0)
        const rows = a.rows?.list
        if (!rows) throw new Error('layer rows')
        rows.forEach((r, z) => {
          if (r.text == null) return
          ;[...r.text].forEach((ch, x) => {
            if (ch === '_') return
            if (ch === '.') return put(x, y, z, 'air')
            if (!pal.has(ch)) throw new Error(`unknown palette key ${ch}`)
            put(x, y, z, pal.get(ch))
          })
        })
        break
      }
      case 'mirror': {
        const ax = nameOf(a.axis) || 'x'
        for (const [k, b] of [...g.entries()]) {
          const [y, z, x] = k.split(',').map(Number)
          if (ax === 'x') put(size[0] - 1 - x, y, z, b); else put(x, y, size[2] - 1 - z, b)
        }
        break
      }
      case 'room': {
        const b = blk(a.block); const fl = a.floor ? blk(a.floor) : b
        const [lo, hi] = bx(a.box)
        const roof = nameOf(a.roof) || 'flat'
        for (let z = lo[2]; z <= hi[2]; z++) for (let x = lo[0]; x <= hi[0]; x++) {
          put(x, lo[1], z, fl)
          const edge = x === lo[0] || x === hi[0] || z === lo[2] || z === hi[2]
          for (let y = lo[1] + 1; y < hi[1]; y++) put(x, y, z, edge ? b : 'air')
        }
        roofCells(put, roof, b, [lo[0], hi[1], lo[2]], [hi[0], hi[1], hi[2]], 'z', 0)
        const dir = nameOf(a.door)
        if (dir) {
          const mx = Math.trunc((lo[0] + hi[0]) / 2); const mz = Math.trunc((lo[2] + hi[2]) / 2)
          const [x, z] = dir === 'north' ? [mx, lo[2]] : dir === 'south' ? [mx, hi[2]] : dir === 'east' ? [hi[0], mz] : [lo[0], mz]
          put(x, lo[1] + 1, z, 'air'); put(x, lo[1] + 2, z, 'air')
        }
        break
      }
      case 'roof': {
        const [lo, hi] = bx(a.box)
        roofCells(put, nameOf(a.style) || 'flat', blk(a.block), lo, hi, nameOf(a.axis) || 'z', num(a.overhang, 0))
        break
      }
      default: throw new Error(`unknown primitive ${p.verb}`)
    }
  }
  // bottom-up order (y, z, x), like the BTreeMap in build.rs
  const cells = [...g.entries()].map(([k, b]) => { const [y, z, x] = k.split(',').map(Number); return [[x, y, z], b] })
  cells.sort((p, q) => p[0][1] - q[0][1] || p[0][2] - q[0][2] || p[0][0] - q[0][0])
  return { size, cells }
}

function roofCells (put, style, b, lo, hi, axis, over) {
  const [x0, x1, z0, z1] = [lo[0] - over, hi[0] + over, lo[2] - over, hi[2] + over]
  if (style === 'none') return
  if (style === 'gable' || style === 'hip') {
    for (let k = 0; ; k++) {
      const y = lo[1] + k
      const [ax0, ax1] = axis === 'z' ? [x0 + k, x1 - k] : [z0 + k, z1 - k]
      if (ax0 > ax1) break
      const [bz0, bz1] = style === 'hip' ? (axis === 'z' ? [z0 + k, z1 - k] : [x0 + k, x1 - k]) : (axis === 'z' ? [z0, z1] : [x0, x1])
      if (bz0 > bz1) break
      for (let a = ax0; a <= ax1; a++) for (let c = bz0; c <= bz1; c++) {
        const edge = a === ax0 || a === ax1 || c === bz0 || c === bz1
        if (edge || ax1 - ax0 <= 1) { if (axis === 'z') put(a, y, c, b); else put(c, y, a, b) }
      }
    }
    return
  }
  for (let z = z0; z <= z1; z++) for (let x = x0; x <= x1; x++) put(x, lo[1], z, b)
}

module.exports = { compile, toWorld, facingId }
