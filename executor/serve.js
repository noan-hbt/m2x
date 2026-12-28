// JSON-lines front end of the executor, so Python (mirror tests, data engine, serving) drives the real server like the simulator.
//   node executor/serve.js [--host 127.0.0.1] [--port 25570] [--user Maax]
// stdin, one JSON object per line: {"id":1,"op":"do","line":"<act> chop expect: ok in 1m"}
//   ops: do {line} | run {ast} | obs | delta | state | heard | setup {cmd:{...}} | quit
// stdout: {"id":1,"ok":true,...}. The first line is {"ready":true} once the bot has spawned. Logs go to stderr.
const mineflayer = require('mineflayer')
const readline = require('readline')
const path = require('path')
const parse = require(path.join(__dirname, '..', 'dsl', 'parse.js'))
const { Executor } = require('./executor')

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d }
const log = o => process.stderr.write(JSON.stringify(o) + '\n')
const send = o => process.stdout.write(JSON.stringify(o) + '\n')

const bot = mineflayer.createBot({
  host: arg('--host', '127.0.0.1'), port: +arg('--port', 25570), username: arg('--user', 'Maax'), version: '1.21.11', auth: 'offline'
})
const ex = new Executor(bot, { log })
bot.on('kicked', r => { log({ kicked: r }); process.exit(1) })
bot.on('error', e => log({ error: e.message }))
bot.on('end', () => { log({ end: true }); process.exit(1) })

async function handle (m) {
  switch (m.op) {
    case 'do': { const r = await ex.do(m.line, parse); return { lines: r.lines, out: r.out } }
    case 'run': return { out: await ex.runSegment(m.ast.ast ?? m.ast) }
    case 'obs': return { obs: ex.obs() }
    case 'delta': return { delta: ex.delta() }
    case 'events': return { events: ex.drainEvents().map(e => `<ev> ${e}`) }
    case 'probe_log': return { log: ex.probeLog }   // probe mode: (tick, line) of the last action's wake points
    case 'state': return { state: ex.state() }
    case 'players': return { players: Object.keys(bot.players).filter(n => n !== bot.username) }
    case 'heard': { const lines = ex.heard; ex.heard = []; return { lines, idle: ex.idle } }   // live: players' chat since the last call
    case 'blocks': return { blocks: m.pos.map(p => ex.blockName(p)) }   // debug: block names at positions
    case 'setup': await ex.setup(m.cmd); return {}
    case 'quit': bot.quit(); setTimeout(() => process.exit(0), 300); return {}
  }
  throw new Error(`unknown op ${m.op}`)
}

bot.once('spawn', async () => {
  ex.attach()
  await bot.waitForChunksToLoad().catch(() => {})
  send({ ready: true })
  // one request at a time, in order
  let chain = Promise.resolve()
  readline.createInterface({ input: process.stdin }).on('line', line => {
    if (!line.trim()) return
    chain = chain.then(async () => {
      let m
      try { m = JSON.parse(line) } catch (e) { return send({ ok: false, error: 'bad json' }) }
      try { send({ id: m.id, ok: true, ...(await handle(m)) }) } catch (e) { log({ err: String(e.stack || e) }); send({ id: m.id, ok: false, error: String(e.message || e) }) }
    })
  })
})
