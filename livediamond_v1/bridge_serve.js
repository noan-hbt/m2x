// LiveDiamond v1 executor bridge: the protocol of executor/serve.js plus periodic telemetry.
//
//   node livediamond_v1/bridge_serve.js [--host 127.0.0.1] [--port 25570] [--user Maax]
//
// executor/serve.js answers one request at a time, so nothing can be read while a long action
// runs. This bridge also pushes a snapshot every LIVEDIAMOND_TELEMETRY_MS (default 2000):
//   {"id":-1,"tele":{...}}   and structured executor logs as {"id":-1,"log":{...}}
// Replies to requests keep the serve.js format, so executor/client.py::Real works unchanged
// (it skips lines whose id is not the one it waits for).
// executor/ and dsl/ are only required, never modified.
const path = require('path')
const readline = require('readline')

const ROOT = path.join(__dirname, '..')

// Light from torches and the like at the bot's feet and head. executor state().light also counts
// daylight, which would make any roofed spot near an opening look lit until night falls.
function blockLight (bot) {
  const position = bot.entity?.position
  if (!position || !bot.blockAt) return null
  return Math.max(0, ...[position, position.offset(0, 1, 0)].map(q => bot.blockAt(q)?.light ?? 0))
}

function snapshot (bot, ex) {
  const state = ex.state()
  const me = ex.me()
  const placed = {}
  let near = 0
  for (const key of ex.placed) {
    const pos = key.split(',').map(Number)
    const name = ex.blockName(pos)
    if (!name || name === 'air') continue
    placed[name] = (placed[name] || 0) + 1
    if (Math.max(Math.abs(pos[0] - me[0]), Math.abs(pos[1] - me[1]), Math.abs(pos[2] - me[2])) <= 6) near++
  }
  return {
    pos: state.pos,
    hp: state.hp,
    food: state.food,
    inv: state.inv,
    armor: state.armor,
    held: state.held,
    offhand: bot.inventory?.slots?.[45]?.name ?? null,
    stored: state.stored,
    deaths: state.stats?.deaths ?? 0,
    light: state.light,
    block_light: blockLight(bot),
    night: state.night,
    sky: ex.sky(),
    in_water: ex.inWater(),
    oxygen: bot.oxygenLevel ?? null,
    dimension: bot.game?.dimension ?? 'overworld',
    placed_blocks: placed,
    placed_near: near
  }
}

function startBridge ({ bot, ex, parse, input, output, intervalMs = 2000, onClose = () => {} }) {
  const send = o => output.write(JSON.stringify(o) + '\n')

  async function handle (m) {
    switch (m.op) {
      case 'do': { const r = await ex.do(m.line, parse); return { lines: r.lines, out: r.out } }
      case 'run': return { out: await ex.runSegment(m.ast.ast ?? m.ast) }
      case 'obs': return { obs: ex.obs() }
      case 'delta': return { delta: ex.delta() }
      case 'probe_log': return { log: ex.probeLog }
      case 'state': return { state: ex.state() }
      case 'telemetry': return { tele: snapshot(bot, ex) }
      case 'players': return { players: Object.keys(bot.players).filter(n => n !== bot.username) }
      case 'heard': { const lines = ex.heard; ex.heard = []; return { lines, idle: ex.idle } }
      case 'blocks': return { blocks: m.pos.map(p => ex.blockName(p)) }
      case 'setup': await ex.setup(m.cmd); return {}
      case 'quit': bot.quit(); setTimeout(() => process.exit(0), 300); return {}
    }
    throw new Error(`unknown op ${m.op}`)
  }

  send({ ready: true })
  const timer = setInterval(() => {
    try {
      send({ id: -1, tele: snapshot(bot, ex) })
    } catch (e) {
      send({ id: -1, log: { err: 'telemetry: ' + String(e.message || e) } })
    }
  }, intervalMs)

  let chain = Promise.resolve() // one request at a time, in order
  const lines = readline.createInterface({ input })
  lines.on('line', line => {
    if (!line.trim()) return
    chain = chain.then(async () => {
      let m
      try { m = JSON.parse(line) } catch { return send({ ok: false, error: 'bad json' }) }
      try {
        send({ id: m.id, ok: true, ...(await handle(m)) })
      } catch (e) {
        send({ id: -1, log: { err: String(e.stack || e) } })
        send({ id: m.id, ok: false, error: String(e.message || e) })
      }
    })
  })
  lines.on('close', () => { clearInterval(timer); onClose() })
  return { stop: () => clearInterval(timer) }
}

function main () {
  const mineflayer = require('mineflayer')
  const parse = require(path.join(ROOT, 'dsl', 'parse.js'))
  const { Executor } = require(path.join(ROOT, 'executor', 'executor'))
  const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d }
  let ready = false
  const log = o => {
    process.stderr.write(JSON.stringify(o) + '\n')
    if (ready) process.stdout.write(JSON.stringify({ id: -1, log: o }) + '\n')
  }
  const bot = mineflayer.createBot({
    host: arg('--host', '127.0.0.1'),
    port: +arg('--port', 25570),
    username: arg('--user', 'Maax'),
    version: '1.21.11',
    auth: 'offline'
  })
  const ex = new Executor(bot, { log })
  bot.on('kicked', r => { log({ kicked: r }); process.exit(1) })
  bot.on('error', e => log({ error: e.message }))
  bot.on('end', () => { log({ end: true }); process.exit(1) })
  bot.once('spawn', async () => {
    ex.attach()
    await bot.waitForChunksToLoad().catch(() => {})
    ready = true
    startBridge({
      bot,
      ex,
      parse,
      input: process.stdin,
      output: process.stdout,
      intervalMs: Number(process.env.LIVEDIAMOND_TELEMETRY_MS) || 2000,
      // The runner is gone: leave the server instead of staying connected as an orphan.
      onClose: () => { bot.quit(); setTimeout(() => process.exit(0), 300) }
    })
  })
}

module.exports = { snapshot, startBridge }
if (require.main === module) main()
