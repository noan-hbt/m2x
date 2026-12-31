// JSON-lines front end of the executor, so Python (mirror tests, data engine, serving) drives the real server like the simulator.
//   node executor/serve.js [--host 127.0.0.1] [--port 25570] [--user Maax] [--state-file path.json] [--no-state-file]
// stdin, one JSON object per line: {"id":1,"op":"do","line":"<act> chop expect: ok in 1m"}
//   ops: do {line} | run {ast} | obs | delta | state | heard | setup {cmd:{...}} | status (OOB) | abort (OOB) | quit
// stdout: {"id":1,"ok":true,...}. The first line is {"ready":true} once the bot has spawned. Logs go to stderr.
const fs = require('fs')
const mineflayer = require('mineflayer')
const readline = require('readline')
const path = require('path')
const parse = require(path.join(__dirname, '..', 'dsl', 'parse.js'))
const { Executor } = require('./executor')

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d }
const hasFlag = k => process.argv.includes(k)
const log = o => process.stderr.write(JSON.stringify(o) + '\n')
const send = o => process.stdout.write(JSON.stringify(o) + '\n')

const user = arg('--user', 'Maax')
const safeUser = String(user).replace(/[^A-Za-z0-9_.-]/g, '_')
const stateFile = hasFlag('--no-state-file')
  ? null
  : arg('--state-file', path.join(__dirname, `.state_${safeUser}.json`))

const bot = mineflayer.createBot({
  host: arg('--host', '127.0.0.1'), port: +arg('--port', 25570), username: user, version: '1.21.11', auth: 'offline'
})

let ex = null
function saveState () {
  if (!stateFile || !ex) return
  try {
    const data = JSON.stringify(ex.exportSnapshot(), null, 2)
    const dir = path.dirname(stateFile)
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true })
    const tmp = `${stateFile}.tmp.${process.pid}`
    fs.writeFileSync(tmp, data, 'utf8')
    try {
      fs.renameSync(tmp, stateFile)
    } catch {
      fs.writeFileSync(stateFile, data, 'utf8')
      try { fs.unlinkSync(tmp) } catch {}
    }
  } catch (e) {
    log({ state_save_err: String(e.message || e) })
  }
}

function loadState () {
  if (!stateFile || !ex) return
  try {
    if (!fs.existsSync(stateFile)) return
    const raw = fs.readFileSync(stateFile, 'utf8')
    const snap = JSON.parse(raw)
    ex.loadSnapshot(snap)
    log({ state_loaded: stateFile, places: ex.places.length, chests: ex.chests.length, eyeThrows: ex.eyeThrows.length })
  } catch (e) {
    log({ state_load_err: String(e.message || e) })
  }
}

ex = new Executor(bot, { log, onStateChange: saveState })

bot.on('kicked', r => { saveState(); log({ kicked: r }); process.exit(1) })
bot.on('error', e => log({ error: e.message }))
bot.on('end', () => { saveState(); log({ end: true }); process.exit(1) })
process.on('SIGINT', () => { saveState(); process.exit(0) })
process.on('SIGTERM', () => { saveState(); process.exit(0) })

function handleOutOfBand (m) {
  if (m.op === 'status') {
    return {
      id: m.id,
      ok: true,
      oob: true,
      idle: ex.idle,
      activeVerb: ex.activeVerb || null,
      hp: bot.health ?? null,
      food: bot.food ?? null,
      pos: bot.entity ? ex.me() : null,
      dim: ex.dimension(),
      uptime_s: Math.round(process.uptime())
    }
  }
  if (m.op === 'abort') {
    const wasBusy = !ex.idle
    ex.abortFlag = true
    try { ex.stopAll() } catch {}
    return { id: m.id, ok: true, oob: true, aborted: wasBusy, idle: ex.idle }
  }
  return null
}

async function handle (m) {
  switch (m.op) {
    case 'do': {
      const r = await ex.do(m.line, parse)
      saveState()
      return { lines: r.lines, out: r.out }
    }
    case 'run': {
      const out = await ex.runSegment(m.ast.ast ?? m.ast)
      saveState()
      return { out }
    }
    case 'obs': return { obs: ex.obs() }
    case 'delta': return { delta: ex.delta() }
    case 'events': return { events: ex.drainEvents().map(e => `<ev> ${e}`) }
    case 'probe_log': return { log: ex.probeLog }   // probe mode: (tick, line) of the last action's wake points
    case 'state': return { state: ex.state() }
    case 'players': return { players: Object.keys(bot.players).filter(n => n !== bot.username) }
    case 'heard': { const lines = ex.heard; ex.heard = []; return { lines, idle: ex.idle } }   // live: players' chat since the last call
    case 'blocks': return { blocks: m.pos.map(p => ex.blockName(p)) }   // debug: block names at positions
    case 'setup': await ex.setup(m.cmd); saveState(); return {}
    case 'save_state': saveState(); return { saved: Boolean(stateFile), path: stateFile }
    case 'quit': saveState(); bot.quit(); setTimeout(() => process.exit(0), 300); return {}
  }
  throw new Error(`unknown op ${m.op}`)
}

bot.once('spawn', async () => {
  ex.attach()
  loadState()
  await bot.waitForChunksToLoad().catch(() => {})
  send({ ready: true, stateFile })
  // Out-of-band ops (`status`, `abort`) execute IMMEDIATELY without waiting behind long actions in `chain`.
  let chain = Promise.resolve()
  readline.createInterface({ input: process.stdin }).on('line', line => {
    if (!line.trim()) return
    let m
    try { m = JSON.parse(line) } catch (e) { return send({ ok: false, error: 'bad json' }) }
    const oob = handleOutOfBand(m)
    if (oob !== null) return send(oob)
    chain = chain.then(async () => {
      try {
        send({ id: m.id, ok: true, ...(await handle(m)) })
      } catch (e) {
        log({ err: String(e.stack || e) })
        send({ id: m.id, ok: false, error: String(e.message || e) })
      }
    })
  })
})
