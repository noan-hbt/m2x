// Lightweight Mineflayer 1.21.11 secondary puppet player for M2X OMEGA BENCH v2 Live Harness.
// Controlled over JSON-lines stdin/stdout (same protocol style as executor/serve.js).
//
// Usage:
//   node bench_omega/puppet_player.js --host 127.0.0.1 --port 25570 --user Thibault
//
// stdin JSON commands:
//   {"id":1,"op":"chat","text":"Tu peux me donner 4 torches ?"}
//   {"id":2,"op":"whisper","target":"Maax","text":"Urgent, viens ici"}
//   {"id":3,"op":"tp","pos":[3100,150,3104]}
//   {"id":4,"op":"tp","target":"Maax","offset":[3,0,2]}
//   {"id":5,"op":"move","pos":[3110,150,3100],"timeout_ms":8000}
//   {"id":6,"op":"move","delta":[6,0,0],"timeout_ms":6000}
//   {"id":7,"op":"inventory"}
//   {"id":8,"op":"hp"}
//   {"id":9,"op":"heard"}
//   {"id":10,"op":"state"}
//   {"id":11,"op":"reset"}
//   {"id":12,"op":"quit"}
//
// stdout JSON responses:
//   First line on spawn: {"ready":true,"user":"Thibault","pos":[x,y,z]}
//   Per command:         {"id":1,"ok":true,...} or {"id":1,"ok":false,"error":"..."}

'use strict'

const mineflayer = require('mineflayer')
const { pathfinder, Movements, goals } = require('mineflayer-pathfinder')
const { Vec3 } = require('vec3')
const readline = require('readline')

const OMEGA_PLAYERS = new Set([
  'Thibault', 'Oceane', 'Mathis', 'Clemence',
  'Gabin', 'Agathe', 'Corentin', 'Margot'
])

const FORBIDDEN_PLAYERS = new Set([
  // Frozen bench/
  'lina', 'tomy', 'sam', 'kev',
  // bench/eval_m2x_comprehensive.py
  'camille', 'remy', 'eva', 'lucas', 'clara', 'paul', 'emma', 'alice', 'bob',
  // bench_hard/
  'kilian', 'solene', 'bastien', 'romane', 'yanis', 'manon', 'dorian', 'aline',
  // omega_v7/demo.py
  'lou'
])

const arg = (k, d) => {
  const i = process.argv.indexOf(k)
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : d
}
const hasFlag = k => process.argv.includes(k)

const host = arg('--host', '127.0.0.1')
const port = Number(arg('--port', '25570'))
const user = arg('--user', 'Thibault')
const version = arg('--version', '1.21.11')
const allowCustom = hasFlag('--allow-custom-name')

const log = o => process.stderr.write(JSON.stringify({ puppet: user, ts: Date.now(), ...o }) + '\n')
const send = o => process.stdout.write(JSON.stringify(o) + '\n')
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

if (FORBIDDEN_PLAYERS.has(user.toLowerCase())) {
  log({ fatal: `Forbidden bench player name rejected: ${user}` })
  process.exit(2)
}
if (!allowCustom && !OMEGA_PLAYERS.has(user)) {
  log({ fatal: `Puppet user '${user}' is not in OMEGA_PLAYERS (${[...OMEGA_PLAYERS].join(', ')})` })
  process.exit(2)
}

function posArr (entity) {
  if (!entity || !entity.position) return [0, 0, 0]
  return [
    Math.floor(entity.position.x),
    Math.floor(entity.position.y),
    Math.floor(entity.position.z)
  ]
}

function dist3 (a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
}

function readInventory (bot) {
  const counts = {}
  const slots = []
  let totalItems = 0
  if (bot.inventory && typeof bot.inventory.items === 'function') {
    for (const item of bot.inventory.items()) {
      if (!item || !item.name) continue
      const n = Number(item.count || 0)
      if (n <= 0) continue
      counts[item.name] = (counts[item.name] || 0) + n
      totalItems += n
      slots.push({ slot: item.slot, name: item.name, count: n })
    }
  }
  return { inv: counts, slots, total_items: totalItems }
}

const bot = mineflayer.createBot({
  host,
  port,
  username: user,
  version,
  auth: 'offline'
})

bot.loadPlugin(pathfinder)

let deathCount = 0
let lastHealth = 20
let hurtEvents = []
let heardMessages = []
let heardWhispers = []
let quitRequested = false

bot.on('health', () => {
  const hp = typeof bot.health === 'number' ? bot.health : 20
  if (hp < lastHealth) {
    hurtEvents.push({
      ts: Date.now(),
      from_hp: lastHealth,
      to_hp: hp,
      delta: Number((lastHealth - hp).toFixed(2)),
      pos: posArr(bot.entity)
    })
  }
  lastHealth = hp
})

bot.on('death', () => {
  deathCount += 1
  hurtEvents.push({
    ts: Date.now(),
    event: 'death',
    death_num: deathCount,
    pos: posArr(bot.entity)
  })
  log({ event: 'death', deathCount })
})

bot.on('chat', (username, message) => {
  if (username === bot.username) return
  heardMessages.push({ ts: Date.now(), from: username, text: message, kind: 'chat' })
})

bot.on('whisper', (username, message) => {
  if (username === bot.username) return
  heardWhispers.push({ ts: Date.now(), from: username, text: message, kind: 'whisper' })
})

bot.on('messagestr', (message) => {
  // Fallback capture for 1.21.11 vanilla whisper formatting: "<Sender> whispers to you: <text>"
  const m = /^(\S+)\s+whispers to you:\s*(.*)$/i.exec(message)
  if (m && m[1] !== bot.username) {
    const text = m[2]
    const dup = heardWhispers.length > 0 &&
      heardWhispers[heardWhispers.length - 1].from === m[1] &&
      heardWhispers[heardWhispers.length - 1].text === text &&
      (Date.now() - heardWhispers[heardWhispers.length - 1].ts) < 500
    if (!dup) {
      heardWhispers.push({ ts: Date.now(), from: m[1], text, kind: 'whisper' })
    }
  }
})

bot.on('kicked', reason => {
  log({ kicked: reason })
  if (!quitRequested) process.exit(1)
})

bot.on('error', err => {
  log({ error: err ? String(err.message || err) : 'unknown error' })
})

bot.on('end', reason => {
  log({ end: reason || true })
  process.exit(quitRequested ? 0 : 1)
})

async function sendCommand (cmdStr, waitMs = 250) {
  const line = cmdStr.startsWith('/') ? cmdStr : `/${cmdStr}`
  bot.chat(line)
  if (waitMs > 0) await sleep(waitMs)
}

async function handleTp (m) {
  let targetPos = null
  if (Array.isArray(m.pos) && m.pos.length === 3) {
    targetPos = m.pos.map(Number)
  } else if (m.target) {
    const p = bot.players[m.target]
    const off = Array.isArray(m.offset) && m.offset.length === 3 ? m.offset.map(Number) : [2, 0, 2]
    if (p && p.entity && p.entity.position) {
      const base = posArr(p.entity)
      targetPos = [base[0] + off[0], base[1] + off[1], base[2] + off[2]]
    } else {
      // Server-side teleport directly to target player when target is outside render distance
      await sendCommand(`/tp ${bot.username} ${m.target}`, 400)
      await sleep(300)
      if (off[0] !== 0 || off[1] !== 0 || off[2] !== 0) {
        await sendCommand(`/tp ${bot.username} ~${off[0]} ~${off[1]} ~${off[2]}`, 300)
      }
      return { pos: posArr(bot.entity), mode: 'target' }
    }
  } else {
    throw new Error('tp requires pos:[x,y,z] or target:"PlayerName"')
  }

  await sendCommand(`/tp ${bot.username} ${targetPos[0] + 0.5} ${targetPos[1]} ${targetPos[2] + 0.5}`, 250)
  const deadline = Date.now() + Number(m.timeout_ms || 4000)
  while (Date.now() < deadline && dist3(posArr(bot.entity), targetPos) > 2.0) {
    await sleep(100)
  }
  try { await bot.waitForChunksToLoad() } catch {}
  return { pos: posArr(bot.entity), target: targetPos }
}

async function handleMove (m) {
  const start = posArr(bot.entity)
  let dest = null
  if (Array.isArray(m.pos) && m.pos.length === 3) {
    dest = m.pos.map(Number)
  } else if (Array.isArray(m.delta) && m.delta.length === 3) {
    dest = [start[0] + Number(m.delta[0]), start[1] + Number(m.delta[1]), start[2] + Number(m.delta[2])]
  } else if (Array.isArray(m.away_from) && m.away_from.length === 3) {
    const away = m.away_from.map(Number)
    const dist = Number(m.dist || 8)
    let dx = start[0] - away[0]
    let dz = start[2] - away[2]
    const norm = Math.hypot(dx, dz) || 1
    dx = Math.round((dx / norm) * dist)
    dz = Math.round((dz / norm) * dist)
    if (dx === 0 && dz === 0) dx = dist
    dest = [start[0] + dx, start[1], start[2] + dz]
  } else {
    throw new Error('move requires pos:[x,y,z], delta:[dx,dy,dz], or away_from:[x,y,z]')
  }

  const timeoutMs = Number(m.timeout_ms || 8000)
  const range = Number(m.range ?? 1.5)
  let arrived = false
  let method = 'pathfinder'

  try {
    const moves = new Movements(bot)
    moves.canDig = false
    moves.allow1by1towers = false
    bot.pathfinder.setMovements(moves)
    const goal = new goals.GoalNear(dest[0], dest[1], dest[2], range)
    await Promise.race([
      bot.pathfinder.goto(goal).then(() => { arrived = true }),
      sleep(timeoutMs)
    ])
    try { bot.pathfinder.stop() } catch {}
  } catch (err) {
    method = 'walk_fallback'
    log({ move_fallback: String(err && err.message ? err.message : err) })
    try {
      await bot.lookAt(new Vec3(dest[0] + 0.5, dest[1] + 1, dest[2] + 0.5), true)
      bot.setControlState('forward', true)
      const endTs = Date.now() + Math.min(timeoutMs, 3000)
      while (Date.now() < endTs && dist3(posArr(bot.entity), dest) > range + 0.5) {
        await sleep(100)
      }
      bot.setControlState('forward', false)
    } catch {}
  }

  const cur = posArr(bot.entity)
  if (dist3(cur, dest) <= range + 1.0) arrived = true
  return { pos: cur, target: dest, arrived, method }
}

async function handle (m) {
  switch (m.op) {
    case 'chat': {
      const text = String(m.text ?? '')
      if (!text) throw new Error('chat requires non-empty text')
      bot.chat(text)
      await sleep(Number(m.wait_ms ?? 150))
      return { sent: text, ts: Date.now() }
    }
    case 'whisper': {
      const target = String(m.target || 'Maax')
      const text = String(m.text ?? '')
      if (!text) throw new Error('whisper requires non-empty text')
      bot.chat(`/msg ${target} ${text}`)
      await sleep(Number(m.wait_ms ?? 150))
      return { sent: text, target, ts: Date.now() }
    }
    case 'tp':
      return handleTp(m)
    case 'move':
      return handleMove(m)
    case 'inventory':
      return readInventory(bot)
    case 'hp': {
      const hp = typeof bot.health === 'number' ? Number(bot.health.toFixed(2)) : 0
      const food = typeof bot.food === 'number' ? Number(bot.food.toFixed(2)) : 0
      return {
        hp,
        food,
        alive: hp > 0,
        deaths: deathCount,
        hurt_events: hurtEvents.slice(),
        pos: posArr(bot.entity)
      }
    }
    case 'heard': {
      const msgs = heardMessages.slice()
      const whis = heardWhispers.slice()
      if (!m.peek) {
        heardMessages = []
        heardWhispers = []
      }
      return { messages: msgs, whispers: whis }
    }
    case 'state': {
      const invObj = readInventory(bot)
      const hp = typeof bot.health === 'number' ? Number(bot.health.toFixed(2)) : 0
      return {
        user: bot.username,
        pos: posArr(bot.entity),
        hp,
        food: typeof bot.food === 'number' ? Number(bot.food.toFixed(2)) : 0,
        alive: hp > 0,
        deaths: deathCount,
        inv: invObj.inv,
        total_items: invObj.total_items,
        time: bot.time ? bot.time.time : 0,
        players: Object.keys(bot.players || {})
      }
    }
    case 'clear_inv': {
      await sendCommand(`/clear ${bot.username}`, 250)
      return readInventory(bot)
    }
    case 'reset': {
      deathCount = 0
      hurtEvents = []
      heardMessages = []
      heardWhispers = []
      if (m.clear_inv !== false) {
        await sendCommand(`/clear ${bot.username}`, 200)
      }
      if (m.heal !== false) {
        await sendCommand(`/effect give ${bot.username} instant_health 1 10 true`, 200)
        await sendCommand(`/effect give ${bot.username} saturation 1 255 true`, 200)
        lastHealth = 20
      }
      return { ok_reset: true, pos: posArr(bot.entity) }
    }
    case 'command': {
      if (!m.cmd) throw new Error('command requires cmd')
      await sendCommand(String(m.cmd), Number(m.wait_ms ?? 250))
      return { executed: m.cmd }
    }
    case 'quit': {
      quitRequested = true
      try { bot.pathfinder.stop() } catch {}
      setTimeout(() => {
        try { bot.quit('bench_omega_done') } catch {}
        setTimeout(() => process.exit(0), 250)
      }, 50)
      return { quitting: true }
    }
    default:
      throw new Error(`unknown puppet op: ${m.op}`)
  }
}

bot.once('spawn', async () => {
  lastHealth = typeof bot.health === 'number' ? bot.health : 20
  try { await bot.waitForChunksToLoad() } catch {}
  send({ ready: true, user: bot.username, pos: posArr(bot.entity) })

  let chain = Promise.resolve()
  const rl = readline.createInterface({ input: process.stdin, terminal: false })
  rl.on('line', line => {
    if (!line.trim()) return
    chain = chain.then(async () => {
      let msg
      try {
        msg = JSON.parse(line)
      } catch {
        return send({ ok: false, error: 'bad json' })
      }
      try {
        const res = await handle(msg)
        send({ id: msg.id, ok: true, ...res })
      } catch (err) {
        log({ err: String(err && err.stack ? err.stack : err), op: msg.op })
        send({ id: msg.id, ok: false, error: String(err && err.message ? err.message : err) })
      }
    })
  })
  rl.on('close', () => {
    if (!quitRequested) {
      quitRequested = true
      try { bot.quit('stdin_closed') } catch {}
      setTimeout(() => process.exit(0), 200)
    }
  })
})
