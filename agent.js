// Generic-action Minecraft agent. Code enumerates every concrete action available in the world right now
// (go to / break / place / use block / use item on / eat / equip / craft / attack / toss), Kev picks the one that
// fulfils the planner's order, Mineflayer executes it.
//
//   node agent.js                 -> runs the order suite in both decision modes (one-stage, two-stage)
//   node agent.js --mode one|two  -> one mode only
//   node agent.js --free          -> stays on the test platform; give orders in game chat:  !do <order>
//   --brain k2 (default: K2-Horizon-4B via llama-server :8090, one stage, mode ignored) | kev (serve_fast.py :8009)
// Results: results/agent_[k2_]<mode>.json (+ every decision in results/agent_<timestamp>.jsonl)

const mineflayer = require('mineflayer')
const { pathfinder, Movements, goals } = require('mineflayer-pathfinder')
const pvp = require('mineflayer-pvp').plugin
const { Vec3 } = require('vec3')
const fs = require('fs')
const path = require('path')

const KEV = 'http://127.0.0.1:8009/v1/systemone'
const TICK_MS = 300
const sleep = ms => new Promise(r => setTimeout(r, ms))
const pretty = n => n.replace(/_/g, ' ')
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? (process.argv[i + 1] ?? true) : d }

const RESULTS = path.join(__dirname, 'results')
fs.mkdirSync(RESULTS, { recursive: true })
const logFile = path.join(RESULTS, `agent_${new Date().toISOString().replace(/[:.]/g, '-')}.jsonl`)
const log = o => fs.appendFileSync(logFile, JSON.stringify(o) + '\n')

const bot = mineflayer.createBot({ host: 'localhost', port: 25570, username: 'KevBot', version: '1.21.11', auth: 'offline' })
bot.loadPlugin(pathfinder)
bot.loadPlugin(pvp)

// ------------------------------------------------------------------ world model
const IGNORE = new Set(['air', 'cave_air', 'void_air', 'smooth_stone', 'barrier', 'stone', 'bedrock'])
const ACTIVATABLE = /door|lever|button|chest|crafting_table|furnace|bed$|trapdoor|fence_gate|barrel|note_block|bell/
const NOT_BREAKABLE = /water|lava|bedrock|barrier/
const NOT_SUPPORT = /water|lava|lever|button|door|sapling|torch|flower|grass$|chest|bed$/
const USE_ON_ITEMS = new Set(['bucket', 'water_bucket', 'bone_meal', 'flint_and_steel', 'shears'])
const EQUIPPABLE = /_sword$|_pickaxe$|_axe$|_shovel$|_hoe$|^shield$|^bow$/
const CRAFT_TARGETS = ['crafting_table', 'stick', 'oak_planks', 'chest', 'furnace', 'torch', 'wooden_pickaxe', 'wooden_sword',
  'stone_pickaxe', 'stone_sword', 'cobblestone_slab', 'cobblestone_stairs', 'oak_slab', 'oak_door', 'ladder', 'bowl', 'oak_fence']
const FREE = process.argv.includes('--free')
const BRAIN = arg('--brain', 'k2')   // k2 (llama-server, port 8090) | kev (serve_fast.py, port 8009)
const HOSTILE = new Set(['zombie', 'skeleton', 'creeper', 'spider', 'husk', 'witch'])

function nearbyBlocks (radius = 9) {
  const me = bot.entity.position.floored()
  const best = new Map()
  for (let dx = -radius; dx <= radius; dx++) for (let dy = -2; dy <= 3; dy++) for (let dz = -radius; dz <= radius; dz++) {
    const b = bot.blockAt(me.offset(dx, dy, dz))
    if (!b || IGNORE.has(b.name)) continue
    if (b.name.endsWith('_door') && b.getProperties().half === 'upper') continue
    const d = Math.hypot(dx, dy, dz)
    if (!best.has(b.name) || best.get(b.name).d > d) best.set(b.name, { b, d })
  }
  return [...best.values()].sort((a, b) => a.d - b.d)
}

function nearbyEntities (radius = 16) {
  const best = new Map()
  for (const e of Object.values(bot.entities)) {
    if (e === bot.entity || !e.name || e.name === 'item' || e.type === 'player' || !e.position) continue
    const d = e.position.distanceTo(bot.entity.position)
    if (d > radius) continue
    if (!best.has(e.name) || best.get(e.name).d > d) best.set(e.name, { e, d })
  }
  return [...best.values()].sort((a, b) => a.d - b.d)
}

const items = () => {
  const m = new Map()
  for (const i of bot.inventory.items()) m.set(i.name, (m.get(i.name) || 0) + i.count)
  return m
}
const findItem = n => bot.inventory.items().find(i => i.name === n)
const craftingTable = () => bot.findBlock({ matching: bot.registry.blocksByName.crafting_table.id, maxDistance: 6 })

function blockLabel (x) {
  const p = x.b.getProperties()
  const st = []
  if ('powered' in p) st.push(`powered=${p.powered}`)
  if ('open' in p) st.push(`open=${p.open}`)
  if (x.b.name.endsWith('sapling')) st.push(`stage=${p.stage}`)
  return `${pretty(x.b.name)}${st.length ? ' (' + st.join(', ') + ')' : ''} ${x.d.toFixed(0)} blocks away`
}

function stateText (order, blocks, ents, inv) {
  const p = bot.entity.position
  const parts = [`Order from the planner: ${order}.`]
  parts.push(`Position ${p.x.toFixed(0)} ${p.y.toFixed(0)} ${p.z.toFixed(0)}. Health ${Math.round(bot.health)}/20, food ${bot.food}/20.`)
  parts.push(`Holding: ${bot.heldItem ? pretty(bot.heldItem.name) : 'nothing'}.`)
  parts.push('Inventory: ' + ([...inv].map(([n, c]) => `${pretty(n)} x${c}`).join(', ') || 'empty') + '.')
  parts.push('Nearby blocks: ' + (blocks.map(blockLabel).join('; ') || 'none') + '.')
  parts.push('Nearby creatures: ' + (ents.map(x => `${pretty(x.e.name)} ${x.d.toFixed(0)} blocks away`).join('; ') || 'none') + '.')
  return parts.join(' ')
}

// ------------------------------------------------------------------ candidates
// Kev matches the order's words against option descriptions, so each description carries the verbs a planner would use.
function useBlockDesc (n, pn) {
  if (/lever/.test(n)) return `Flip / pull / toggle the ${pn} (right-click it)`
  if (/button/.test(n)) return `Press / push the ${pn}`
  if (/door|trapdoor|fence_gate/.test(n)) return `Open or close the ${pn}`
  if (/chest|barrel/.test(n)) return `Open the ${pn} to look inside`
  if (/crafting_table/.test(n)) return `Open the ${pn} interface`
  if (/furnace/.test(n)) return `Open the ${pn}`
  if (/bed$/.test(n)) return `Sleep in the ${pn}`
  return `Use / interact with the ${pn} (right-click it)`
}
function useOnDesc (it, n) {
  const pn = pretty(n)
  if (it === 'bucket') return /water|lava/.test(n) ? `Fill the bucket with ${pn} (scoop up the ${pn})` : null
  if (it === 'water_bucket') return NOT_SUPPORT.test(n) ? null : `Pour the water bucket out onto the ${pn}`
  if (it === 'bone_meal') return /sapling|grass_block|wheat|carrots|potatoes|beetroots/.test(n) ? `Use bone meal on the ${pn} to make it grow` : null
  if (it === 'flint_and_steel') return NOT_SUPPORT.test(n) ? null : `Light a fire on the ${pn} with flint and steel`
  return null
}
const near = (v, r = 2.5) => bot.entity.position.distanceTo(v.offset(0.5, 0, 0.5)) < r

function candidates (order, blocks, ents, inv) {
  const c = {}
  for (const x of blocks) {
    const n = x.b.name, pn = pretty(n)
    if (!near(x.b.position)) c[`goto_block:${n}`] = `Walk / go to the ${pn}`   // already there: not an action any more
    if (!NOT_BREAKABLE.test(n)) c[`break:${n}`] = /_log$|_wood$|_stem$/.test(n)
      ? `Chop / gather / collect wood from the ${pn} (break / mine the tree)`
      : `Break / mine / destroy / chop the ${pn}`
    if (ACTIVATABLE.test(n)) c[`use_block:${n}`] = useBlockDesc(n, pn)
  }
  for (const [it] of inv) {
    const pi = pretty(it)
    if (bot.registry.blocksByName[it]) {
      for (const x of blocks.filter(x => !NOT_SUPPORT.test(x.b.name)).slice(0, 3)) {   // nearest 3 supports only: placement combos flood the choice
        const above = bot.blockAt(x.b.position.offset(0, 1, 0))
        if (!NOT_SUPPORT.test(x.b.name) && above?.name === 'air') c[`place:${it}:${x.b.name}`] = `Place / put a ${pi} block on top of the ${pretty(x.b.name)}`
      }
    }
    if (USE_ON_ITEMS.has(it)) for (const x of blocks) { const d = useOnDesc(it, x.b.name); if (d) c[`use_on:${it}:${x.b.name}`] = d }
    if (bot.registry.foodsByName?.[it] && bot.food < 20) c[`eat:${it}`] = `Eat a ${pi}`
    if (EQUIPPABLE.test(it) && bot.heldItem?.name !== it) c[`equip:${it}`] = `Equip / hold / take out the ${pi}`
    if (/throw|drop|toss|get rid|jette/i.test(order)) c[`toss:${it}`] = `Throw away / drop / get rid of all the ${pi}`
  }
  const table = craftingTable()
  for (const t of CRAFT_TARGETS) {
    const id = bot.registry.itemsByName[t]?.id
    if (id != null && bot.recipesFor(id, null, 1, table).length) c[`craft:${t}`] = `Craft / make ${pretty(t)}${t.endsWith('s') ? '' : 's'}`
  }
  for (const x of ents) {
    const pn = pretty(x.e.name)
    if (x.d > 3) c[`goto_entity:${x.e.name}`] = `Walk / go to the ${pn}`
    c[`attack:${x.e.name}`] = `Attack / kill / hit the ${pn}`
  }
  const m = order.match(/(-?\d+)[ ,]+(-?\d+)[ ,]+(-?\d+)/)
  if (m) c[`goto_xyz:${m[1]}:${m[2]}:${m[3]}`] = `Walk to the coordinates ${m[1]} ${m[2]} ${m[3]}`
  if (!FREE) c.wait = 'Do nothing and wait'   // free mode: an order is active, "wait" is just a sink Kev falls into
  return c
}

const VERBS = {
  goto: 'Walk somewhere: to a block, a creature or coordinates',
  break: 'Break or mine a block',
  place: 'Place a block from the inventory',
  use_block: 'Use / open / press / flip a block in the world',
  use_on: 'Use an item from the inventory on a block (bucket, bone meal, flint and steel...)',
  eat: 'Eat food',
  equip: 'Hold a tool or weapon in hand',
  craft: 'Craft an item',
  attack: 'Attack or kill a creature',
  toss: 'Throw items away',
  wait: 'Do nothing'
}
const verbOf = k => k.startsWith('goto') ? 'goto' : k.split(':')[0]

async function kev (state, qs) {
  const t0 = performance.now()
  const r = await fetch(KEV, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ state, model: 'kev-latest', questions: qs }) })
  const j = await r.json()
  if (!j.answers) throw new Error('kev: ' + JSON.stringify(j).slice(0, 300))
  return { a: j.answers, ms: performance.now() - t0, tokens: j.usage?.input_tokens }
}

const Q_ACT = 'You control a Minecraft player. Which action carries out the order from the planner right now?'
const Q_VERB = 'You control a Minecraft player. What kind of action carries out the order from the planner right now?'
const Q_DONE = { type: 'noul', instructions: 'Has the order from the planner already been carried out?' }

// ------------------------------------------------------------------ K2-Horizon-4B (llama-server, OpenAI chat API)
// Free-text reason (~30-40 tokens: shorter reasons cost a lot of accuracy, see results/llm_bench_k2_styles*.jsonl),
// then DONE and ACTION lines. A GBNF grammar guarantees the format and a key from the list.
const K2 = arg('--k2', 'http://127.0.0.1:8090')
const K2_SYSTEM = 'You are the brain of a Minecraft survival player who carries out orders from a planner. ' +
  'Be brief: one sentence of at most 20 words naming the deciding fact (never repeat the order or the state), ' +
  'then the answer lines exactly in the requested format.'
let lastChoice = null
// actions already executed for the current order: the model cannot tell "done" from the world state alone
let history = [], historyOrder = null
async function k2 (state, cands, order) {
  if (order !== historyOrder) { history = []; historyOrder = order }
  const keys = Object.keys(cands)
  // options first, state last: the option list changes less often than the state, so more prompt prefix is cache-reused
  const user = `Possible actions:\n${keys.map(k => `- ${k}: ${cands[k]}`).join('\n')}\n\n${state}\n` +
    `Actions already carried out for this order: ${history.length ? history.join(', ') : 'none yet'}.\n\n` +
    'Is the order already fully carried out? Which single action carries out the order right now? ' +
    "Reply with one reason line, then 'DONE: yes' or 'DONE: no', then 'ACTION: <key>' using one key from the list."
  const grammar = 'root ::= reason "\\n" "DONE: " ("yes" | "no") "\\n" "ACTION: " ans\nreason ::= [^\\n<]{1,200}\n' +
    `ans ::= ${keys.map(k => JSON.stringify(k)).join(' | ')}\n`
  const body = { messages: [{ role: 'system', content: K2_SYSTEM }, { role: 'user', content: user }],
    max_tokens: 120, temperature: 0.1, top_k: 40, cache_prompt: true, grammar }
  const t0 = performance.now()
  const r = await fetch(K2 + '/v1/chat/completions', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
  const j = await r.json()
  const text = j.choices?.[0]?.message?.content ?? ''
  const ms = performance.now() - t0
  const act = [...text.matchAll(/ACTION:\s*(\S+)/g)].pop()?.[1]
  const done = history.length && /DONE:\s*yes/i.test(text) ? 1 : 0   // nothing executed yet -> cannot be done
  const choice = act in cands ? act : (lastChoice in cands ? lastChoice : null)   // invalid -> keep previous action
  return { choice, done, ms, text, tokens: j.usage?.prompt_tokens, out_tokens: j.usage?.completion_tokens, valid: act in cands }
}

async function decide (mode, order) {
  const blocks = nearbyBlocks(), ents = nearbyEntities(), inv = items()
  const state = stateText(order, blocks, ents, inv)
  const cands = candidates(order, blocks, ents, inv)
  let choice, probs, ms = 0, done, tokens
  if (BRAIN === 'k2') {
    const r = await k2(state, cands, order)
    lastChoice = r.choice
    if (r.text) console.log(`  [k2 ${Math.round(r.ms)} ms, ${r.tokens}+${r.out_tokens} tok] ${r.text.replace(/\n/g, ' | ')}`)
    return { state, cands, choice: r.choice, probs: r.choice ? { [r.choice]: 1 } : {}, ms: r.ms, done: r.done, tokens: r.tokens,
      blocks, ents, text: r.text, valid: r.valid }
  }
  if (mode === 'one') {
    const r = await kev(state, { act: { type: 'choice', instructions: Q_ACT, criteria: cands }, done: Q_DONE })
    choice = r.a.act.choice; probs = r.a.act.probabilities; done = r.a.done.noul; ms = r.ms; tokens = r.tokens
  } else {
    const verbs = Object.fromEntries(Object.entries(VERBS).filter(([v]) => Object.keys(cands).some(k => verbOf(k) === v)))
    const r1 = await kev(state, { verb: { type: 'choice', instructions: Q_VERB, criteria: verbs }, done: Q_DONE })
    const verb = r1.a.verb.choice
    const sub = Object.fromEntries(Object.entries(cands).filter(([k]) => verbOf(k) === verb))
    ms = r1.ms; done = r1.a.done.noul; tokens = r1.tokens
    if (Object.keys(sub).length === 1) { choice = Object.keys(sub)[0]; probs = { [choice]: 1 } } else {
      const r2 = await kev(state, { act: { type: 'choice', instructions: Q_ACT, criteria: sub } })
      choice = r2.a.act.choice; probs = r2.a.act.probabilities; ms += r2.ms
    }
    probs = { ...probs, _verb: verb, _verb_p: r1.a.verb.probabilities[verb] }
  }
  return { state, cands, choice, probs, ms, done, tokens, blocks, ents }
}

// ------------------------------------------------------------------ execution
let current = { key: null, tk: { cancelled: true } }
function stopAll () {
  current.tk.cancelled = true
  try { bot.pvp.stop() } catch {}
  try { bot.pathfinder.setGoal(null) } catch {}
  try { bot.stopDigging() } catch {}
  bot.clearControlStates()
}
const nearestBlock = name => nearbyBlocks().find(x => x.b.name === name)?.b
const nearestEntity = name => nearbyEntities().find(x => x.e.name === name)?.e
// pathfinder can grind for a long time on unreachable goals: cap every move
const goTo = (goal, ms = 8000) => Promise.race([bot.pathfinder.goto(goal).catch(() => {}), sleep(ms).then(() => bot.pathfinder.stop())])
const goNear = (pos, r = 2) => goTo(new goals.GoalNear(pos.x, pos.y, pos.z, r))
let windowOpened = false

async function execute (key, tk) {
  const [verb, a, b, c] = key.split(':')
  switch (verb) {
    case 'goto_block': { const bl = nearestBlock(a); if (bl) await goNear(bl.position, 2); break }
    case 'goto_entity': { const e = nearestEntity(a); if (e) await goNear(e.position, 2); break }
    case 'goto_xyz': await goNear(new Vec3(+a, +b, +c), 1); break
    case 'break': {
      // lowest matching block first (tree trunk base, not the canopy)
      const fy = bot.entity.position.y
      const bl = bot.findBlocks({ matching: bot.registry.blocksByName[a].id, maxDistance: 10, count: 64 }).map(v => bot.blockAt(v)).sort((p, q) => Math.abs(p.position.y - fy) - Math.abs(q.position.y - fy) || p.position.distanceTo(bot.entity.position) - q.position.distanceTo(bot.entity.position))[0]
      if (!bl) break
      await goTo(new goals.GoalLookAtBlock(bl.position, bot.world, { reach: 4.5 }))
      if (!tk.cancelled) await bot.dig(bot.blockAt(bl.position), true).catch(e => log({ err: String(e), key }))
      break
    }
    case 'place': {
      const ref = nearestBlock(b); const it = findItem(a); if (!ref || !it) break
      await goNear(ref.position, 3); if (tk.cancelled) break
      await bot.equip(it, 'hand'); await bot.placeBlock(bot.blockAt(ref.position), new Vec3(0, 1, 0)).catch(e => log({ err: String(e), key }))
      break
    }
    case 'use_block': {
      const bl = nearestBlock(a); if (!bl) break
      await goNear(bl.position, 2); if (tk.cancelled) break
      await bot.lookAt(bl.position.offset(0.5, 0.5, 0.5), true)
      await bot.activateBlock(bot.blockAt(bl.position)).catch(e => log({ err: String(e), key }))
      await sleep(600); if (bot.currentWindow) bot.closeWindow(bot.currentWindow)
      break
    }
    case 'use_on': {
      const bl = nearestBlock(b); const it = findItem(a); if (!bl || !it) break
      await goNear(bl.position, 2); if (tk.cancelled) break
      await bot.equip(it, 'hand'); await bot.lookAt(bl.position.offset(0.5, 0.8, 0.5), true)
      if (/water|lava/.test(b)) { bot.activateItem(); await sleep(300); bot.deactivateItem() } else await bot.activateBlock(bot.blockAt(bl.position)).catch(e => log({ err: String(e), key }))
      break
    }
    case 'eat': { const it = findItem(a); if (it) { await bot.equip(it, 'hand'); await bot.consume().catch(() => {}) } break }
    case 'equip': { const it = findItem(a); if (it) await bot.equip(it, 'hand'); break }
    case 'craft': {
      const table = craftingTable(); if (table) await goNear(table.position, 2)
      const rec = bot.recipesFor(bot.registry.itemsByName[a].id, null, 1, table)[0]
      if (rec) await bot.craft(rec, 1, table).catch(e => log({ err: String(e), key }))
      break
    }
    case 'attack': {
      const e = nearestEntity(a); if (!e) break
      const sw = bot.inventory.items().find(i => i.name.endsWith('_sword')); if (sw) await bot.equip(sw, 'hand')
      bot.pvp.attack(e)
      while (!tk.cancelled && e.isValid) await sleep(100)
      break
    }
    case 'toss': { const it = findItem(a); if (it) await bot.toss(it.type, null, items().get(a)).catch(() => {}); break }
    case 'wait': await sleep(500); break
  }
}

function start (key) {
  stopAll()
  const tk = { cancelled: false }
  current = { key, tk }
  history.push(key)
  execute(key, tk).catch(e => log({ err: String(e), key })).finally(() => { if (current.tk === tk) current = { key: null, tk: { cancelled: true } } })
}

// ------------------------------------------------------------------ test platform + scenarios
let P // platform centre (floor at P.y - 1)
const at = (dx, dy, dz) => `${P.x + dx} ${P.y + dy} ${P.z + dz}`
const pos = (dx, dy, dz) => new Vec3(P.x + dx, P.y + dy, P.z + dz)
const cmd = async (c, wait = 120) => { bot.chat(c); await sleep(wait) }

const LAYOUT = {
  gold_block: [7, 0, 4], diamond_block: [5, 0, -6], glass: [-4, 0, 3], oak_log: [-6, 0, -5], crafting_table: [2, 0, 6],
  chest: [-2, 0, -7], hay_block: [-7, 0, 7], lever: [4, 0, 0], oak_door: [-7, 0, 2], water: [-3, -1, -3], oak_sapling: [3, 0, -3]
}
const L = n => pos(...LAYOUT[n])

async function resetWorld () {
  stopAll()
  const r = 10
  await cmd(`/fill ${at(-r, -1, -r)} ${at(r, -1, r)} smooth_stone`)
  await cmd(`/fill ${at(-r, 0, -r)} ${at(r, 5, r)} air`)
  await cmd(`/fill ${at(-r - 1, 0, -r - 1)} ${at(r + 1, 1, -r - 1)} barrier`); await cmd(`/fill ${at(-r - 1, 0, r + 1)} ${at(r + 1, 1, r + 1)} barrier`)
  await cmd(`/fill ${at(-r - 1, 0, -r - 1)} ${at(-r - 1, 1, r + 1)} barrier`); await cmd(`/fill ${at(r + 1, 0, -r - 1)} ${at(r + 1, 1, r + 1)} barrier`)
  await cmd('/kill @e[type=!player]')
  for (const [n, [x, y, z]] of Object.entries(LAYOUT)) {
    if (n === 'oak_door') { await cmd(`/setblock ${at(x, y, z)} oak_door[half=lower,facing=east]`); await cmd(`/setblock ${at(x, y + 1, z)} oak_door[half=upper,facing=east]`); continue }
    if (n === 'lever') { await cmd(`/setblock ${at(x, y, z)} lever[face=floor]`); continue }
    if (n === 'water') { await cmd(`/setblock ${at(x, y - 1, z)} stone`); await cmd(`/setblock ${at(x, y, z)} water`); continue }
    if (n === 'oak_sapling') { await cmd(`/setblock ${at(x, y - 1, z)} dirt`); await cmd(`/setblock ${at(x, y, z)} oak_sapling`); continue }
    await cmd(`/setblock ${at(x, y, z)} ${n}`)
  }
  await cmd(`/summon pig ${at(-5, 0, -1)} {NoAI:1b}`); await cmd(`/summon cow ${at(6, 0, 7)} {NoAI:1b}`); await cmd(`/summon sheep ${at(0, 0, -5)} {NoAI:1b}`)
  await cmd('/clear KevBot'); await cmd('/effect clear KevBot'); await cmd('/effect give KevBot saturation 1 20 true'); await cmd('/effect give KevBot instant_health 1 5 true')
  for (const g of ['cobblestone 16', 'dirt 16', 'apple 3', 'bucket 1', 'diamond_sword 1', 'iron_pickaxe 1', 'oak_planks 8', 'bone_meal 4'])
    await cmd(`/give KevBot ${g}`)
  await cmd(`/tp KevBot ${P.x + 0.5} ${P.y} ${P.z + 0.5} 0 0`, 1200)
}

const blockIs = (v, name) => bot.blockAt(v)?.name === name
const SCENARIOS = [
  { order: 'Go to the gold block', expect: 'goto_block:gold_block', ok: () => bot.entity.position.distanceTo(L('gold_block')) < 3 },
  { order: 'Walk over to the cow', expect: 'goto_entity:cow', ok: () => { const e = nearestEntity('cow'); return e && bot.entity.position.distanceTo(e.position) < 3.2 } },
  { order: () => `Go to the position ${P.x - 8} ${P.y} ${P.z + 8}`, expect: () => `goto_xyz:${P.x - 8}:${P.y}:${P.z + 8}`, ok: () => bot.entity.position.distanceTo(pos(-8, 0, 8)) < 2.5 },
  { order: 'Break the glass block', expect: 'break:glass', ok: () => !blockIs(L('glass'), 'glass') },
  { order: 'Chop down the oak log', expect: 'break:oak_log', ok: () => !blockIs(L('oak_log'), 'oak_log') },
  { order: 'Place a cobblestone block on top of the diamond block', expect: 'place:cobblestone:diamond_block', ok: () => blockIs(L('diamond_block').offset(0, 1, 0), 'cobblestone') },
  { order: 'Flip the lever', expect: 'use_block:lever', ok: () => bot.blockAt(L('lever'))?.getProperties().powered === true },
  { order: 'Open the door', expect: 'use_block:oak_door', ok: () => bot.blockAt(L('oak_door'))?.getProperties().open === true },
  { order: 'Open the chest', expect: 'use_block:chest', ok: () => windowOpened },
  { order: 'Fill the bucket with water', expect: 'use_on:bucket:water', ok: () => items().has('water_bucket') },
  { order: 'Use bone meal on the sapling', expect: 'use_on:bone_meal:oak_sapling', ok: () => (items().get('bone_meal') || 0) < 4 },
  { order: 'Craft a crafting table', expect: 'craft:crafting_table', ok: () => items().has('crafting_table') },
  { order: 'Make some sticks', expect: 'craft:stick', ok: () => items().has('stick') },
  { order: 'Equip the diamond sword', expect: 'equip:diamond_sword', ok: () => bot.heldItem?.name === 'diamond_sword' },
  { order: 'Eat an apple', expect: 'eat:apple', setup: ['/effect clear KevBot', '/effect give KevBot hunger 6 255 true'], ok: () => (items().get('apple') || 0) < 3 },
  { order: 'Kill the pig', expect: 'attack:pig', ok: () => !nearestEntity('pig') },
  { order: 'Get rid of the dirt in your inventory', expect: 'toss:dirt', ok: () => !items().has('dirt') }
]

async function runSuite (mode) {
  const res = []
  for (const sc of SCENARIOS) {
    const order = typeof sc.order === 'function' ? sc.order() : sc.order
    const expect = typeof sc.expect === 'function' ? sc.expect() : sc.expect
    await resetWorld()
    for (const c of sc.setup || []) await cmd(c)
    if (sc.setup) { const w = Date.now(); while (bot.food >= 18 && Date.now() - w < 8000) await sleep(200); await cmd('/effect clear KevBot') }
    windowOpened = false
    const t0 = Date.now()
    let first = null, ticks = 0, ok = false, doneBefore = null, doneAfter = null, lat = []
    while (Date.now() - t0 < 25000) {
      const tt = Date.now()
      if (sc.ok()) { ok = true; break }
      if (!current.key) {
        const d = await decide(mode, order)
        ticks++; lat.push(d.ms)
        if (!first) {
          const ranked = Object.entries(d.probs).filter(([k]) => !k.startsWith('_')).sort((x, y) => y[1] - x[1]).map(x => x[0])
          first = { choice: d.choice, n_cands: Object.keys(d.cands).length, tokens: d.tokens, p_expected: d.probs[expect] ?? 0,
            rank_expected: mode === 'one' ? ranked.indexOf(expect) + 1 : null, verb: d.probs._verb, verb_ok: d.probs._verb ? d.probs._verb === verbOf(expect) : null }
          doneBefore = d.done
        }
        log({ brain: BRAIN, mode, order, choice: d.choice, expect, ms: d.ms, done: d.done, n: Object.keys(d.cands).length, text: d.text })
        start(d.choice)
      }
      await sleep(Math.max(50, 100 - (Date.now() - tt)))
    }
    stopAll(); await sleep(300)
    if (ok) doneAfter = (await decide(mode, order)).done
    const r = { mode, order, expect, ok, first_choice_ok: first?.choice === expect, ...first, decisions: ticks,
      secs: +((Date.now() - t0) / 1000).toFixed(1), kev_ms: Math.round(lat.reduce((a, b) => a + b, 0) / (lat.length || 1)),
      done_before: doneBefore && +doneBefore.toFixed(2), done_after: doneAfter && +doneAfter.toFixed(2) }
    res.push(r)
    console.log(`${ok ? 'OK ' : 'XX '} ${(first?.choice === expect ? '1st✓' : '1st✗')} ${order.padEnd(52)} -> ${first?.choice} (p=${(first?.p_expected ?? 0).toFixed(2)}, ${first?.n_cands} cands, ${r.kev_ms} ms, done ${r.done_before}→${r.done_after})`)
  }
  const acc = k => res.filter(r => r[k]).length
  console.log(`\n[${mode}] success ${acc('ok')}/${res.length}, first choice right ${acc('first_choice_ok')}/${res.length}`)
  fs.writeFileSync(path.join(RESULTS, `agent_${BRAIN === 'k2' ? 'k2_' : ''}${mode}.json`), JSON.stringify(res, null, 1))
}

bot.on('windowOpen', () => { windowOpened = true })
bot.once('spawn', async () => {
  const mv = new Movements(bot)
  mv.canDig = false; mv.allow1by1towers = false; mv.allowParkour = false; mv.scafoldingBlocks = [] // (sic: library spelling)
  bot.pathfinder.setMovements(mv)
  bot.pvp.movements = mv
  await sleep(1500)
  const p = bot.entity.position.floored()
  P = new Vec3(p.x, 120, p.z)
  await cmd('/gamerule spawn_mobs false'); await cmd('/gamerule advance_time false'); await cmd('/time set 1000')
  if (arg('--free')) {
    await resetWorld()
    let order = arg('--order', null), last = null
    bot.on('chat', (u, m) => {
      if (m.startsWith('!do ')) { order = m.slice(4); stopAll() }
      else if (m.trim() === '!tp' && u !== bot.username) { order = null; stopAll(); bot.chat(`/tp ${bot.username} ${u}`) }
    })
    if (arg('--tpto')) await cmd(`/tp ${bot.username} ${arg('--tpto')}`)
    console.log('free mode: type "!do <order>" or "!tp" in game chat')
    while (true) {
      if (order && !current.key) {
        const d = await decide(arg('--mode', 'one'), order)
        const top = Object.entries(d.probs).filter(([k]) => !k.startsWith('_')).sort((a, b) => b[1] - a[1]).slice(0, 5)
        log({ brain: BRAIN, order, choice: d.choice, done: d.done, top, ms: Math.round(d.ms), text: d.text, state: d.state })
        console.log(`${d.choice}  done=${d.done.toFixed(2)}  top=${top.map(([k, v]) => k + ':' + v.toFixed(2)).join(' ')}`)
        if (!d.choice) { await sleep(1000); continue }
        if (d.done > 0.5) { bot.chat(`done (${d.done.toFixed(2)})`); order = null; last = null } else {
          if (d.choice !== last) bot.chat(`-> ${d.choice}`)
          last = d.choice; start(d.choice)
        }
      }
      await sleep(TICK_MS)
    }
  }
  const modes = arg('--mode') ? [arg('--mode')] : ['one', 'two']
  for (const m of modes) { console.log(`\n===== mode ${m} =====`); await runSuite(m) }
  bot.quit(); process.exit(0)
})
bot.on('kicked', r => { console.error('kicked', r); process.exit(1) })
bot.on('error', e => console.error('error', e.message))
