// Drop-in replacement for executor/serve.js adding:
//   1. Real Minecraft 3D WebGL viewer via `prismarine-viewer` (if installed):
//        - /mc/    -> 3rd-person orbit camera around Maax (real 1.21.4 MC textures/sky/chunks/mobs)
//        - /mc-fp/ -> 1st-person POV literally inside Maax's eyes
//   2. Read-only JSON world tap (`GET /world`) + browser chat bridge (`POST /say`)
// Zero changes to executor/executor.js!
const http = require('http')
const path = require('path')
const readline = require('readline')
const mineflayer = require('mineflayer')
const { Vec3 } = require('vec3')
const parse = require(path.join(__dirname, '..', 'dsl', 'parse.js'))
const { Executor } = require(path.join(__dirname, '..', 'executor', 'executor'))

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d }
const log = o => process.stderr.write(JSON.stringify(o) + '\n')
const send = o => process.stdout.write(JSON.stringify(o) + '\n')

const VIEWER_PORT = parseInt(process.env.M2X_VIEWER_TAP_PORT || arg('--tap-port', '8767'), 10)
const PV_VIEW_DIST = parseInt(process.env.M2X_PV_VIEW_DISTANCE || '6', 10)
const VOXEL_R = parseInt(process.env.M2X_VIEWER_RADIUS || '13', 10)
const VOXEL_DY_MIN = -6
const VOXEL_DY_MAX = 7

const bot = mineflayer.createBot({
  host: arg('--host', '127.0.0.1'),
  port: +arg('--port', 25570),
  username: arg('--user', 'Maax'),
  version: '1.21.11',
  auth: 'offline',
})
const ex = new Executor(bot, { log })
bot.on('kicked', r => { log({ kicked: r }); process.exit(1) })
bot.on('error', e => log({ error: e.message }))
bot.on('end', () => { log({ end: true }); process.exit(1) })

const NON_OCCLUDING = new Set([
  'air', 'cave_air', 'void_air', 'water', 'lava', 'short_grass', 'tall_grass',
  'fern', 'large_fern', 'dead_bush', 'dandelion', 'poppy', 'torch', 'wall_torch',
  'leaf_litter', 'pink_petals', 'wildflowers', 'seagrass', 'tall_seagrass',
  'kelp', 'kelp_plant', 'snow', 'sugar_cane', 'wheat', 'carrots', 'potatoes',
  'oak_sapling', 'birch_sapling', 'spruce_sapling', 'glass', 'glass_pane',
])
const isOpen = n => !n || NON_OCCLUDING.has(n) || n.endsWith('_tulip') || n.endsWith('_leaves') || n.endsWith('_door') || n.endsWith('_fence') || n.endsWith('_bed')

let cachedSnap = null
let cachedAt = 0
let posHistory = []
let lastHistAt = 0

function goalCoords () {
  const g = bot.pathfinder && bot.pathfinder.goal
  if (!g) return null
  if (typeof g.x === 'number' && typeof g.z === 'number') {
    return [Math.round(g.x), typeof g.y === 'number' ? Math.round(g.y) : Math.floor(bot.entity.position.y), Math.round(g.z)]
  }
  return null
}

function buildSnapshot () {
  const now = Date.now()
  if (cachedSnap && now - cachedAt < 240) return cachedSnap
  if (!bot.entity) return { ready: false, t: now }

  const p = bot.entity.position
  const bx = Math.floor(p.x)
  const by = Math.floor(p.y)
  const bz = Math.floor(p.z)

  if (now - lastHistAt > 600) {
    const last = posHistory[posHistory.length - 1]
    if (!last || Math.hypot(p.x - last[0], p.y - last[1], p.z - last[2]) > 0.45) {
      posHistory.push([+p.x.toFixed(2), +p.y.toFixed(2), +p.z.toFixed(2)])
      if (posHistory.length > 90) posHistory.shift()
    }
    lastHistAt = now
  }

  const voxels = []
  const maxVox = 1800
  const v = new Vec3(0, 0, 0)
  const hasOpenNeighbor = (x, y, z) => {
    const dirs = [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]]
    for (const [dx, dy, dz] of dirs) {
      v.set(x + dx, y + dy, z + dz)
      const nb = bot.blockAt(v)
      if (!nb || isOpen(nb.name)) return true
    }
    return false
  }
  outer:
  for (let dx = -VOXEL_R; dx <= VOXEL_R; dx++) {
    for (let dz = -VOXEL_R; dz <= VOXEL_R; dz++) {
      if (dx * dx + dz * dz > (VOXEL_R + 0.5) * (VOXEL_R + 0.5)) continue
      for (let dy = VOXEL_DY_MAX; dy >= VOXEL_DY_MIN; dy--) {
        const wx = bx + dx, wy = by + dy, wz = bz + dz
        v.set(wx, wy, wz)
        const blk = bot.blockAt(v)
        if (!blk || blk.name === 'air' || blk.name === 'cave_air' || blk.name === 'void_air') continue
        if (blk.name === 'short_grass' || blk.name === 'tall_grass' || blk.name === 'leaf_litter') continue
        if (blk.name !== 'water' && blk.name !== 'lava' && !blk.name.includes('torch') && !hasOpenNeighbor(wx, wy, wz)) continue
        voxels.push([dx, dy, dz, blk.name])
        if (voxels.length >= maxVox) break outer
      }
    }
  }

  const entities = []
  for (const e of Object.values(bot.entities)) {
    if (!e || e === bot.entity || !e.position) continue
    const dist = e.position.distanceTo(p)
    if (dist > 34) continue
    entities.push({
      id: e.id,
      type: e.type,
      name: e.name || e.type,
      user: e.username || null,
      x: +(e.position.x - p.x).toFixed(2),
      y: +(e.position.y - p.y).toFixed(2),
      z: +(e.position.z - p.z).toFixed(2),
      dist: +dist.toFixed(1),
    })
  }
  entities.sort((a, b) => a.dist - b.dist)

  let st = {}
  try { st = ex.state() } catch {}
  let biome = '?'
  try {
    const bb = bot.blockAt(bot.entity.position)?.biome
    biome = bb?.name || bot.registry.biomes[bb?.id]?.name || '?'
  } catch {}
  const tod = ex.tod ? ex.tod() : 0
  const hh = String((Math.floor(tod / 1000) + 6) % 24).padStart(2, '0')
  const mm = String(Math.floor((tod % 1000) * 60 / 1000)).padStart(2, '0')

  cachedSnap = {
    ready: true,
    t: now,
    pv: hasPV,
    user: bot.username,
    pos: [+p.x.toFixed(2), +p.y.toFixed(2), +p.z.toFixed(2)],
    blockPos: [bx, by, bz],
    yaw: +(bot.entity.yaw || 0).toFixed(3),
    pitch: +(bot.entity.pitch || 0).toFixed(3),
    onGround: !!bot.entity.onGround,
    hp: Math.ceil(bot.health ?? 20),
    food: Math.ceil(bot.food ?? 20),
    sat: Math.floor(bot.foodSaturation ?? 0),
    air: Math.ceil(bot.oxygenLevel ?? 20),
    day: st.day ?? 1,
    clock: `${hh}:${mm}`,
    night: !!st.night,
    rain: !!bot.isRaining,
    light: st.light ?? 0,
    biome,
    held: st.held || null,
    worn: st.armor || [null, null, null, null],
    inv: st.inv || {},
    free: ex.freeSlots ? ex.freeSlots() : 36,
    deaths: ex.deaths || 0,
    activeVerb: ex.activeVerb || null,
    idle: !!ex.idle,
    goal: goalCoords(),
    players: Object.keys(bot.players || {}).filter(n => n !== bot.username),
    trail: posHistory.slice(-60),
    entities: entities.slice(0, 48),
    voxels,
  }
  cachedAt = now
  return cachedSnap
}

let hasPV = false

function attachPrismarineViewer (app, server) {
  let WorldView, pvCommon, SocketIO
  try {
    // Load WorldView directly to avoid requiring server-side node `canvas` (used only by viewer.js headless PNG rendering).
    ;({ WorldView } = require('prismarine-viewer/viewer/lib/worldView'))
    pvCommon = require('prismarine-viewer/lib/common')
    SocketIO = require('socket.io')
  } catch (e) {
    log({ pv_unavailable: String(e.message || e) })
    return
  }

  const { setupRoutes } = pvCommon
  setupRoutes(app, '/mc')
  setupRoutes(app, '/mc-fp')

  const pvVersion = '1.21.4' // latest texture atlas & blockState JSON; matches 1.21.11 via version.js
  function mountSocket (prefix, firstPerson) {
    const io = SocketIO(server, {
      path: `${prefix}/socket.io`,
      cors: { origin: '*' },
      transports: ['websocket', 'polling'],
    })
    io.on('connection', socket => {
      try {
        socket.emit('version', pvVersion)
        const wv = new WorldView(bot.world, PV_VIEW_DIST, bot.entity.position, socket)
        wv.init(bot.entity.position)
        const botPosition = () => {
          if (!bot.entity) return
          const packet = { pos: bot.entity.position, yaw: bot.entity.yaw, addMesh: !firstPerson }
          if (firstPerson) packet.pitch = bot.entity.pitch
          socket.emit('position', packet)
          wv.updatePosition(bot.entity.position)
        }
        bot.on('move', botPosition)
        wv.listenToBot(bot)
        socket.on('disconnect', () => {
          bot.removeListener('move', botPosition)
          try { wv.removeListenersFromBot(bot) } catch {}
        })
      } catch (e) {
        log({ pv_sock_err: String(e.message || e) })
      }
    })
  }
  mountSocket('/mc', false)
  mountSocket('/mc-fp', true)
  hasPV = true
  log({ pv_ready: true, version: pvVersion, viewDistance: PV_VIEW_DIST })
}

function startTapServer () {
  let express
  try { express = require('express') } catch {}

  if (express) {
    const app = express()
    app.get('/world', (req, res) => {
      res.setHeader('cache-control', 'no-store')
      res.json(buildSnapshot())
    })
    app.post('/say', express.json({ limit: '4kb' }), (req, res) => {
      try {
        const j = req.body || {}
        const who = String(j.user || 'ZeiK_0').replace(/[^A-Za-z0-9_]/g, '').slice(0, 16) || 'ZeiK_0'
        const msg = String(j.msg || '').replace(/\s+/g, ' ').trim().slice(0, 220)
        if (!msg) return res.status(400).json({ ok: false, error: 'empty' })
        ex.heard.push(`<chat ${who}> ${msg}`)
        if (ex.chatHalt && !ex.idle) ex.chatFlag = true
        try { bot.chat(`[web] <${who}> ${msg}`) } catch {}
        return res.json({ ok: true })
      } catch (e) {
        return res.status(400).json({ ok: false, error: String(e.message || e) })
      }
    })
    const server = http.createServer(app)
    attachPrismarineViewer(app, server)
    server.on('error', e => log({ viewer_tap_err: String(e.message || e) }))
    server.listen(VIEWER_PORT, '127.0.0.1', () => log({ viewer_tap: `http://127.0.0.1:${VIEWER_PORT}/world`, pv: hasPV }))
    return
  }

  // Minimal fallback without express
  const srv = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url.startsWith('/world')) {
      res.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' })
      res.end(JSON.stringify(buildSnapshot()))
      return
    }
    if (req.method === 'POST' && req.url.startsWith('/say')) {
      let buf = ''
      req.on('data', ch => { if (buf.length < 4096) buf += ch })
      req.on('end', () => {
        try {
          const j = JSON.parse(buf || '{}')
          const who = String(j.user || 'ZeiK_0').replace(/[^A-Za-z0-9_]/g, '').slice(0, 16) || 'ZeiK_0'
          const msg = String(j.msg || '').replace(/\s+/g, ' ').trim().slice(0, 220)
          if (!msg) { res.writeHead(400); res.end('{"ok":false}'); return }
          ex.heard.push(`<chat ${who}> ${msg}`)
          if (ex.chatHalt && !ex.idle) ex.chatFlag = true
          try { bot.chat(`[web] <${who}> ${msg}`) } catch {}
          res.writeHead(200, { 'content-type': 'application/json' }); res.end('{"ok":true}')
        } catch (e) { res.writeHead(400); res.end(JSON.stringify({ ok: false, error: String(e) })) }
      })
      return
    }
    res.writeHead(404); res.end('not found')
  })
  srv.listen(VIEWER_PORT, '127.0.0.1', () => log({ viewer_tap: `http://127.0.0.1:${VIEWER_PORT}/world`, pv: false }))
}

async function handle (m) {
  switch (m.op) {
    case 'do': { const r = await ex.do(m.line, parse); return { lines: r.lines, out: r.out } }
    case 'run': return { out: await ex.runSegment(m.ast.ast ?? m.ast) }
    case 'obs': return { obs: ex.obs() }
    case 'delta': return { delta: ex.delta() }
    case 'probe_log': return { log: ex.probeLog }
    case 'state': return { state: ex.state() }
    case 'players': return { players: Object.keys(bot.players).filter(n => n !== bot.username) }
    case 'heard': { const lines = ex.heard; ex.heard = []; return { lines, idle: ex.idle } }
    case 'blocks': return { blocks: m.pos.map(p => ex.blockName(p)) }
    case 'setup': await ex.setup(m.cmd); return {}
    case 'quit': bot.quit(); setTimeout(() => process.exit(0), 300); return {}
  }
  throw new Error(`unknown op ${m.op}`)
}

bot.once('spawn', async () => {
  ex.attach()
  await bot.waitForChunksToLoad().catch(() => {})
  startTapServer()
  send({ ready: true })
  let chain = Promise.resolve()
  readline.createInterface({ input: process.stdin }).on('line', line => {
    if (!line.trim()) return
    chain = chain.then(async () => {
      let m
      try { m = JSON.parse(line) } catch { return send({ ok: false, error: 'bad json' }) }
      try { send({ id: m.id, ok: true, ...(await handle(m)) }) } catch (e) { log({ err: String(e.stack || e) }); send({ id: m.id, ok: false, error: String(e.message || e) }) }
    })
  })
})
