// M2X executor: runs DSL segments (AST from dsl/parse.js) on a real server with mineflayer and reports the same
// Outcome as the simulator (sim/src/actions.rs): status dur cause note items hp events failed_expect res.
// Also writes the <obs> sheet and <d> deltas in the simulator's format (sim/src/obs.rs).
//
// The semantics of every verb follow the simulator; differences are listed in executor/README.md.
const { pathfinder, Movements, goals } = require('mineflayer-pathfinder')
const { Vec3 } = require('vec3')
const D = require('./data')
const B = require('./build')
const { fmtCond } = require('./fmt')
const { runActivity, entityState, isBaby, isShorn, isTamed } = require('./activities')
const { watchStationRecipes, runStation } = require('./stations')


const sleep = ms => new Promise(r => setTimeout(r, ms))
const DAY = 24000
const JUNK = ['dirt', 'gravel', 'granite', 'diorite', 'andesite', 'tuff', 'cobbled_deepslate', 'rotten_flesh', 'poisonous_potato',
  'netherrack', 'sand', 'flint', 'wheat_seeds', 'spider_eye']
const LIVING = new Set(['player', 'mob', 'hostile', 'animal', 'passive', 'water_creature', 'ambient'])
const NO_BREAK = ['chest', 'trapped_chest', 'barrel', 'crafting_table', 'furnace', 'blast_furnace', 'smoker', 'barrier', 'bedrock', 'obsidian', 'nether_portal', 'end_portal_frame', 'spawner']
const DANGER_EXEMPT_VERBS = new Set(['flee', 'avoid', 'retreat', 'fight', 'attack', 'eat', 'equip', 'equip_best', 'ascend', 'pillar_up', 'swim_up', 'shield', 'shoot'])
const RANGED_HOSTILES = new Set(['skeleton', 'stray', 'bogged', 'pillager', 'witch', 'blaze', 'ghast'])
const OVERHEAD_HOSTILES = new Set(['ghast', 'blaze', 'phantom', 'ender_dragon', 'wither'])
const BOSSES = new Set(['ender_dragon', 'wither', 'warden', 'elder_guardian'])
const BRIDGE_BLOCKS = ['cobblestone', 'cobbled_deepslate', 'dirt', 'netherrack', 'andesite', 'diorite', 'granite', 'stone', 'deepslate']

// ------------------------------------------------------------------ halts (same kinds as sim::Halt)
class Halt extends Error {
  constructor (kind, cause = null, note = '') { super(`${kind} ${cause ?? ''} ${note}`); this.kind = kind; this.cause = cause; this.note = note }
}
const fail = (cause, note = '') => { throw new Halt('fail', cause, note) }

// ------------------------------------------------------------------ small helpers
const bdist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
const v3 = p => new Vec3(p[0], p[1], p[2])
const arr = v => [Math.floor(v.x), Math.floor(v.y), Math.floor(v.z)]
const pkey = p => p.join(',')
const TIERS = ['wooden', 'stone', 'copper', 'golden', 'iron', 'diamond', 'netherite']   // same order as sim/src/data.rs
const tier = n => { const i = TIERS.findIndex(t => n.startsWith(t)); return i < 0 ? 9 : i }
const num = v => typeof v === 'number' ? v : (v && typeof v.dur === 'number' ? v.dur : null)
const nArg = (a, k, def) => { const x = num(a[k]); return x == null ? def : Math.max(0, Math.trunc(x)) }
const asName = v => v == null ? null : typeof v === 'string' ? v : (v.name ?? null)
const fmtDur = s => {
  s = Math.round(s)
  return s < 120 ? `${s}s` : s < 7200 ? `${Math.floor((s + 30) / 60)}m` : `${Math.floor((s + 1800) / 3600)}h`
}
function itemIds (v) {
  if (!v) return []
  if (v.name) return D.itemsOf(v.name, false)
  if (v.tag) return D.itemsOf(v.tag, true)
  if (v.list) return v.list.flatMap(itemIds)
  return []
}
function valLabel (v) {
  if (!v) return '?'
  if (v.name) return v.name
  if (v.tag) return 'tag:' + v.tag
  if (v.ref && v.i != null) return `$${v.ref}${v.i}`
  if (v.place) return '@' + v.place
  if (v.entity) return '#' + v.entity + (v.ref ? '.' + v.ref : '')
  return '?'
}
const interactionArgs = { fail, itemIds, num, nArg, asName }
const CROPS = new Map(Object.values(D.mc.farm.crops).map(([block, max]) => [block, max]))

function interest (n) {
  if (CROPS.has(n)) return [95, 'crop']
  const base = n.replace(/^deepslate_/, '')
  switch (base) {
    case 'diamond_ore': case 'emerald_ore': case 'ancient_debris': return [100, 'ore']
    case 'end_crystal': return [99, 'crystal']
    case 'end_portal': case 'end_portal_frame': case 'nether_portal': return [98, 'portal']
    case 'spawner': return [96, 'spawner']
    case 'chest': case 'barrel': return [90, 'store']
    case 'crafting_table': case 'furnace': case 'blast_furnace': case 'smoker':
    case 'stonecutter': case 'smithing_table': case 'enchanting_table': case 'anvil':
    case 'chipped_anvil': case 'damaged_anvil': case 'brewing_stand': return [85, 'station']
    case 'obsidian': return [82, 'resource']
    case 'short_grass': case 'tall_grass': case 'dandelion': case 'poppy': case 'cornflower':
    case 'oxeye_daisy': case 'azure_bluet': case 'allium': case 'red_tulip': case 'orange_tulip':
    case 'white_tulip': case 'pink_tulip': case 'lily_of_the_valley': return [48, 'resource']
    case 'sweet_berry_bush': case 'cactus': case 'dead_bush': case 'brown_mushroom': case 'red_mushroom':
    case 'pumpkin': case 'melon': case 'sugar_cane': case 'clay': case 'kelp': case 'seagrass': return [65, 'resource']
    case 'nether_bricks': return [72, 'structure']
    case 'soul_sand': return [58, 'resource']
    case 'gold_ore': return [80, 'ore']
    case 'lava': return [75, 'liquid']
    case 'iron_ore': return [70, 'ore']
    case 'redstone_ore': case 'lapis_ore': return [50, 'ore']
    case 'coal_ore': return [45, 'ore']
    case 'copper_ore': return [40, 'ore']
    case 'water': return [30, 'liquid']
    // placed / valuable blocks a player notices (same list as sim/src/obs.rs)
    case 'gold_block': case 'iron_block': case 'diamond_block': case 'emerald_block': case 'lapis_block': case 'redstone_block': return [55, 'block']
    case 'glass': case 'glass_pane': return [20, 'block']
  }
  if (n.endsWith('_bed')) return [80, 'station']
  if (D.isLog(n) && !n.endsWith('_stem')) return [60, 'tree']
  return null
}
const INTERESTING = [...D.blocks.keys()].filter(n => interest(n))

class Executor {
  constructor (bot, { log = () => {}, onStateChange = () => {} } = {}) {
    this.bot = bot
    watchStationRecipes(bot)
    this.log = log
    this.onStateChange = onStateChange
    // persistent memory (same fields as the simulator)
    this.places = []          // [name, pos]
    this.chests = []          // pos
    this.chestInv = new Map() // pkey -> [[item, n], ...] as last seen
    this.routines = new Map()
    this.blueprints = new Map()
    this.builds = new Map()   // name -> [origin, facing]
    this.projects = []
    this.focus = null
    this.notes = []
    this.tasks = []
    this.keep = []
    this.placed = new Set()   // pkey of blocks the bot placed (place / build), like sim `placed`
    this.explored = new Set()
    this.lastDeath = null     // { pos, dim, by, ts }
    this.eyeThrows = []       // [{ pos, vec, yaw, sinking, dim, ts }, ...]
    this.portals = []         // [{ ow: [x,y,z], nh: [x,y,z] }, ...]
    this.abortFlag = false
    // references of the last <obs>
    this.obsBlocks = []       // [pos, name]
    this.obsEnts = []         // entity id or null
    this.obsNight = false
    this.obsHp = 20
    // action state
    this.events = []
    this.chat = []
    this.interrupts = { hurt: false, hostile: 0 }
    // live play: messages from real players, drained by serve.js `heard`; a message halts the running action
    // (`<res> interrupted`) when chatHalt is on, so the brain reads it at once instead of after a long action
    this.heard = []
    this.chatHalt = false
    this.chatFlag = false
    // probe mode (wake-head labelling, same rule as sim/src/sim.rs check_halts): every new <d>/<ev> during an
    // action is a candidate wake-up point, logged; halt at point `halt` (1-based, 0 = never) or at tick `at`;
    // the hurt/hostile rule only from tick `after` on
    this.probe = { on: false, halt: 0, at: 0, after: 0 }
    this.probeN = 0
    this.probeLog = []
    this.probeEv0 = 0
    this.obsHb = new Map()      // probe: closest distance bucket reported per observed hostile
    this.untils = []
    this.untilId = 0
    this.deadline = null
    this.activeExpectWithin = null
    this.serverDifficulty = null
    this.progress = 0
    this.lastOk = false
    this.idle = true
    this.hurtFlag = false
    this.died = null
    this.lastHealth = null
    this.deathMsg = null
    this._inSeq = 0
    this._airTimer = null
  }

  drainEvents () {
    const ev = this.events.slice()
    this.events = []
    return ev
  }

  _rankRecipe (r) {
    return r.in.reduce((s, [i]) => s + (this.count1(i) > 0 || (i.endsWith('_planks') && this.count1(i.replace(/_planks$/, '_log')) > 0) ? 0
      : /^(oak_|cobblestone$|stick$|coal$)/.test(i) ? 1 : 2), 0)
  }

  // ================================================================== bot wiring
  attach () {
    const bot = this.bot
    bot.loadPlugin(pathfinder)
    const mv = new Movements(bot)
    mv.canDig = false            // open-ground navigation by default; capped dig fallback when blocked (underground verbs keep canDig=true)
    mv.allow1by1towers = false   // no scaffolding (as in the simulator and agent.js)
    mv.scafoldingBlocks = []    // (sic: the library's spelling; 'scaffoldingBlocks' is ignored)
    mv.allowParkour = false
    mv.allowSprinting = true
    mv.liquidCost = 8            // strongly prefer dry land over swimming into ponds/underwater holes
    for (const n of NO_BREAK) { const b = bot.registry.blocksByName[n]; if (b) mv.blocksCantBreak.add(b.id) }
    for (const n of Object.keys(bot.registry.blocksByName)) if (n.endsWith('_bed')) mv.blocksCantBreak.add(bot.registry.blocksByName[n].id)
    this.mv = mv
    bot.pathfinder.setMovements(mv)
    bot.pathfinder.thinkTimeout = 4000
    this.lastHealth = bot.health
    bot.on('health', () => this.onHealth())
    bot.on('death', () => this.onDeath())
    // Idle drowning safety reflex: pathGoto only swims up while actively navigating.
    if (this._airTimer) clearInterval(this._airTimer)
    this._airTimer = setInterval(() => {
      try {
        if (!this.idle || !this.bot.entity) return
        if (this.inWater() && this.safeAir() < 16) {
          this.bot.setControlState('jump', true)
        } else if (!this.inWater() || this.safeAir() >= 19) {
          this.bot.setControlState('jump', false)
        }
      } catch {}
    }, 500)
    bot.once('end', () => { if (this._airTimer) { clearInterval(this._airTimer); this._airTimer = null } })
    if (process.env.M2X_TRACE) {   // debug: every block change near the bot, with the bot's position
      bot.on('blockUpdate', (o, n) => {
        if (o && n && o.name !== n.name && n.position.distanceTo(bot.entity.position) < 8) this.log({ blk: arr(n.position), from: o.name, to: n.name, me: this.me() })
      })
    }
    const hear = (who, msg) => {
      if (!who || who === bot.username) return
      const t = String(msg).trim()
      if (t.endsWith(']') || /^(Teleported|Gave|Set |Killed|Summoned|Changed|Applied|Removed|Cleared|Made|Unknown|Incorrect)/.test(t)) return   // command feedback, not chat
      this.heard.push(`<chat ${who}> ${String(msg).replace(/\s+/g, ' ').trim().slice(0, 240)}`)
      if (this.chatHalt && !this.idle) this.chatFlag = true
    }
    bot.on('chat', hear)
    bot.on('whisper', hear)
    bot.on('messagestr', (m, pos) => {
      if (pos === 'game_info') return
      if (m.startsWith(bot.username + ' ') && /was |drowned|burned|fell|died|blew up|hit the ground|tried to swim|starved|suffocated|went up in flames/.test(m)) this.deathMsg = m
    })
  }

  onHealth () {
    const hp = this.bot.health
    const lost = Math.ceil(this.lastHealth ?? hp) - Math.ceil(Math.max(hp, 0))
    this.lastHealth = hp
    if (process.env.M2X_TRACE) this.log({ health: hp, lost, me: this.me(), ground: this.bot.entity.onGround, food: this.bot.food, feet: this.blockName(this.me()), head: this.blockName([this.me()[0], this.me()[1] + 1, this.me()[2]]) })
    if (lost <= 0) return
    this.hurtFlag = true   // the fatal blow is reported too, like the simulator's hurt()
    const by = this.hurtCause()
    if (by && by !== 'starve' && by !== 'fire' && by !== 'lava' && by !== 'drowned') this.events.push(`hurt ${lost} by ${by}`)
  }

  hurtCause () {
    const bot = this.bot
    const me = bot.entity.position
    const feet = bot.blockAt(me)?.name
    if (feet === 'lava') return 'lava'
    if (this.safeAir() === 0) return 'drowned'
    if (bot.food === 0) return 'starve'
    if ((bot.entity.metadata?.[0] ?? 0) & 1) return 'fire'
    let best = null
    for (const e of Object.values(bot.entities)) {
      if (e === bot.entity || !LIVING.has(e.type) || !D.hostile.has(e.name)) continue
      const d = e.position.distanceTo(me)
      const reach = e.name === 'skeleton' || e.name === 'stray' ? 20 : 5
      if (d <= reach && (!best || d < best[0])) best = [d, e.name]
    }
    return best ? '#' + best[1] : 'fall'
  }

  onDeath () {
    this.deaths = (this.deaths || 0) + 1
    const p = this.me()
    const m = this.deathMsg || ''
    let by = 'killed'
    const slain = m.match(/(?:slain|shot|blown up|killed|fireballed) by (\w+)/)
    if (slain) by = slain[1].toLowerCase()
    else if (/lava|swim in lava/.test(m)) by = 'lava'
    else if (/drowned/.test(m)) by = 'drowned'
    else if (/fell|hit the ground|doomed to fall/.test(m)) by = 'fall'
    else if (/starved/.test(m)) by = 'starve'
    else if (/burn|flames/.test(m)) by = 'fire'
    else if (/blew up/.test(m)) by = 'creeper'
    this.deathMsg = null
    const dim = this.dimension()
    this.lastDeath = { pos: p, dim, by, ts: Date.now() }
    this.places = this.places.filter(x => x[0] !== 'last_death')
    this.places.push(['last_death', p])
    this.events.push(`died ${by} at (${p[0]},${p[1]},${p[2]})`)
    this.died = by
    try { this.onStateChange() } catch {}
  }

  // ================================================================== basic state
  me () { return arr(this.bot.entity.position) }
  dimension () {
    const raw = String(this.bot.game?.dimension || 'overworld').replace(/^minecraft:/, '').toLowerCase()
    if (raw === 'the_nether' || raw === 'nether') return 'the_nether'
    if (raw === 'the_end' || raw === 'end') return 'the_end'
    return raw || 'overworld'
  }

  exportSnapshot () {
    const bpObj = {}
    for (const [k, v] of this.blueprints.entries()) {
      if (v && Array.isArray(v.size) && Array.isArray(v.cells)) bpObj[k] = { size: v.size, cells: v.cells }
    }
    return {
      version: 1,
      ts: Date.now(),
      places: this.places,
      chests: this.chests,
      chestInv: Object.fromEntries(this.chestInv),
      notes: this.notes,
      projects: this.projects,
      focus: this.focus,
      blueprints: bpObj,
      routines: Object.fromEntries(this.routines),
      lastDeath: this.lastDeath,
      eyeThrows: this.eyeThrows,
      portals: this.portals,
      keep: this.keep
    }
  }

  loadSnapshot (snap) {
    if (!snap || typeof snap !== 'object') return
    if (Array.isArray(snap.places)) this.places = snap.places
    if (Array.isArray(snap.chests)) this.chests = snap.chests
    if (snap.chestInv && typeof snap.chestInv === 'object') {
      this.chestInv = new Map(Object.entries(snap.chestInv))
    }
    if (Array.isArray(snap.notes)) this.notes = snap.notes
    if (Array.isArray(snap.projects)) this.projects = snap.projects
    if (snap.focus !== undefined) this.focus = snap.focus
    if (snap.blueprints && typeof snap.blueprints === 'object') {
      this.blueprints = new Map(Object.entries(snap.blueprints))
    }
    if (snap.routines && typeof snap.routines === 'object') {
      this.routines = new Map(Object.entries(snap.routines))
    }
    if (snap.lastDeath && typeof snap.lastDeath === 'object') this.lastDeath = snap.lastDeath
    if (Array.isArray(snap.eyeThrows)) this.eyeThrows = snap.eyeThrows.slice(-8)
    if (Array.isArray(snap.portals)) this.portals = snap.portals.slice(-8)
    if (Array.isArray(snap.keep)) this.keep = snap.keep
  }
  // game ticks; the server sends the time once a second, so interpolate with the wall clock (capped at 2 s)
  now () {
    const age = this.bot.time.age
    if (age !== this.ageSeen) { this.ageSeen = age; this.ageWall = Date.now() }
    const t = age + Math.min((Date.now() - this.ageWall) / 50, 40)
    this.lastNow = Math.max(this.lastNow ?? 0, t)
    return this.lastNow
  }
  tod () { return ((this.bot.time.timeOfDay % DAY) + DAY) % DAY }
  isNight () { const d = this.tod(); return d >= 13000 && d < 23000 }
  blockName (p) { return this.bot.blockAt(v3(p))?.name ?? 'air' }

  invItems () { return this.bot.inventory.items() }
  invNames () { return [...new Set(this.invItems().map(i => i.name))] }
  count1 (n) { return this.invItems().filter(i => i.name === n).reduce((s, i) => s + i.count, 0) }
  count (ids) { const s = new Set(ids); return this.invItems().filter(i => s.has(i.name)).reduce((t, i) => t + i.count, 0) }
  freeSlots () { return this.bot.inventory.emptySlotCount() }
  canFitAny (names) {
    if (this.freeSlots() > 0) return true
    const set = new Set(names)
    return this.invItems().some(i => set.has(i.name) && i.count < (D.items.get(i.name)?.stack ?? 64))
  }
  worn () { return [5, 6, 7, 8].map(s => this.bot.inventory.slots[s]?.name ?? null) }
  invCounts () {
    const m = new Map()
    for (const i of this.invItems()) m.set(i.name, (m.get(i.name) || 0) + i.count)
    for (const w of this.worn()) if (w) m.set(w, (m.get(w) || 0) + 1)
    return m
  }
  toolNames () { return this.invNames().filter(n => /_(pickaxe|axe|shovel|hoe|sword)$|^shears$/.test(n)) }
  heldName () { return this.bot.heldItem?.name ?? null }
  armorPoints () { return this.worn().reduce((s, w) => s + (w ? (D.armor.get(w)?.[1] ?? 0) : 0), 0) }

  async hold (name) {
    if (this.heldName() === name) return true
    const it = this.invItems().find(i => i.name === name)
    if (!it) return false
    await this.bot.equip(it, 'hand')
    return true
  }

  hostileDist () {
    const me = this.bot.entity.position
    let best = 999
    for (const e of Object.values(this.bot.entities)) {
      if (e === this.bot.entity || !LIVING.has(e.type) || !D.hostile.has(e.name)) continue
      best = Math.min(best, e.position.distanceTo(me))
    }
    return best
  }

  // Danger interrupt check: ignores sealed-cave ground mobs (>4.2m dy), but ALWAYS detects overhead
  // ranged/flying hostiles (Ghast, Blaze, Phantom, Dragon, Wither) even when |dy| > 4.2.
  hasImmediateThreat (meleeDist) {
    const me = this.bot.entity.position
    const rangedDist = Math.max(meleeDist, 12)
    for (const e of Object.values(this.bot.entities)) {
      if (e === this.bot.entity || !LIVING.has(e.type) || !D.hostile.has(e.name)) continue
      const dy = Math.abs(e.position.y - me.y)
      const isOverhead = OVERHEAD_HOSTILES.has(e.name)
      if (!isOverhead && dy > 4.2) continue
      if (isOverhead && dy > 28) continue
      const d = e.position.distanceTo(me)
      const lim = e.name === 'ghast' ? Math.max(rangedDist, 36)
        : e.name === 'blaze' ? Math.max(rangedDist, 20)
        : e.name === 'phantom' ? Math.max(rangedDist, 16)
        : RANGED_HOSTILES.has(e.name) ? rangedDist : meleeDist
      if (d < lim) return true
    }
    return false
  }

  nearestSameLevelHostile (maxDist = 20) {
    const me = this.bot.entity.position
    let best = null
    let bestD = maxDist
    for (const e of Object.values(this.bot.entities)) {
      if (e === this.bot.entity || !LIVING.has(e.type) || !D.hostile.has(e.name)) continue
      if (Math.abs(e.position.y - me.y) > 5.0) continue
      const d = e.position.distanceTo(me)
      if (d < bestD) { bestD = d; best = e }
    }
    return best ? [Math.floor(best.position.x), Math.floor(best.position.y), Math.floor(best.position.z)] : null
  }

  nearbyStationPos (name, radius = 6) {
    const id = this.bot.registry.blocksByName[name]?.id
    if (id == null) return null
    const b = this.bot.findBlock({ matching: id, maxDistance: radius })
    return b ? [b.position.x, b.position.y, b.position.z] : null
  }

  light () {
    const p = this.me()
    let l = 0
    for (const q of [p, [p[0], p[1] + 1, p[2]]]) {
      const b = this.bot.blockAt(v3(q))
      if (!b) continue
      const sky = this.isNight() ? Math.max(0, (b.skyLight ?? 0) - 11) : (b.skyLight ?? 0)
      l = Math.max(l, b.light ?? 0, sky)
    }
    return l
  }

  sky () {
    const p = this.me()
    for (let y = p[1] + 1; y < Math.min(p[1] + 80, 320); y++) {
      const b = this.bot.blockAt(new Vec3(p[0], y, p[2]))
      if (!b) return true
      if (b.name !== 'air' && b.name !== 'cave_air' && b.name !== 'void_air') return false
    }
    return true
  }

  // ================================================================== halts
  check () {
    if (this.abortFlag) { this.abortFlag = false; throw new Halt('interrupted', 'interrupted', 'aborted') }
    if (this.died) { const by = this.died; this.died = null; throw new Halt('died', null, by) }
    if (this.deadline != null && this.now() >= this.deadline) throw new Halt('timeout')
    for (let i = this.untils.length - 1; i >= 0; i--) {
      const [id, c, base] = this.untils[i]
      if (this.eval(c, base, { k: 0 })) throw new Halt('until', null, id)
    }
    if (this.probe.on && !this.idle) {
      const lines = []
      const d = this.delta(true)
      if (d) lines.push(d)
      for (const e of this.events.slice(this.probeEv0)) lines.push(`<ev> ${e}`)
      this.probeEv0 = this.events.length
      let halt = this.probe.at > 0 && this.now() >= this.probe.at
      if (lines.length) {
        this.probeN++
        const t = this.now()
        for (const l of lines) this.probeLog.push([t, l])
        halt = halt || this.probeN === this.probe.halt
      }
      if (halt) throw new Halt('interrupted', null, 'wake')
    }
    if (this.chatFlag) { this.chatFlag = false; throw new Halt('interrupted', null, 'wake') }
    if (this.now() < this.probe.after) { this.hurtFlag = false; return }
    const exempt = DANGER_EXEMPT_VERBS.has(this.activeVerb)
    if (this.interrupts.hurt && this.hurtFlag) {
      this.hurtFlag = false
      if (!exempt) throw new Halt('interrupted', null, 'hurt')
    }
    if (!exempt && this.interrupts.hostile > 0 && this.hasImmediateThreat(this.interrupts.hostile)) throw new Halt('interrupted', null, 'danger')
  }

  stopAll () {
    const bot = this.bot
    try { bot.pathfinder.stop(); bot.pathfinder.setGoal(null) } catch {}
    try { bot.stopDigging() } catch {}
    try { bot.deactivateItem() } catch {}
    bot.clearControlStates()
  }

  // Await `p` while checking halts every 100 ms; on a halt, stop everything and rethrow.
  async guard (p) {
    let timer
    const watch = new Promise((resolve, reject) => {
      timer = setInterval(() => { try { this.check() } catch (e) { reject(e) } }, 100)
    })
    try {
      return await Promise.race([p, watch])
    } catch (e) {
      if (e instanceof Halt) { p.catch(() => {}); this.stopAll() }
      throw e
    } finally { clearInterval(timer) }
  }

  async spend (secs) {
    const end = Date.now() + secs * 1000
    this.check()
    while (Date.now() < end) { await sleep(Math.min(100, end - Date.now())); this.check() }
  }

  // ================================================================== positions / targets
  rel (pos) {
    const me = this.me()
    return pos.map((c, k) => typeof c === 'number' ? c : me[k] + (c === '~' ? 0 : parseInt(c.slice(1), 10)))
  }
  placePos (n) { for (let i = this.places.length - 1; i >= 0; i--) if (this.places[i][0] === n) return this.places[i][1]; return null }
  facingPos (which) {
    const [x, y, z] = this.me()
    return which === 'below' ? [x, y - 1, z] : which === 'above' ? [x, y + 2, z] : [x, y, z - 1]   // front = north, as in the simulator
  }

  findBlocks (c, names, r, max) {
    const ids = names.map(n => this.bot.registry.blocksByName[n]?.id).filter(x => x != null)
    if (!ids.length) return []
    const found = this.bot.findBlocks({ point: v3(c), matching: ids, maxDistance: r, count: Math.max(max, 1) * 4 })
    return found.map(arr).sort((a, b) => bdist(a, c) - bdist(b, c)).slice(0, max)
  }

  living () { return Object.values(this.bot.entities).filter(e => e !== this.bot.entity && LIVING.has(e.type) && e.position) }
  drops () { return Object.values(this.bot.entities).filter(e => e.name === 'item' && e.position) }
  dropName (e) { try { return e.getDroppedItem()?.name ?? null } catch { return null } }

  nearestMob (kind, name) {
    const me = this.bot.entity.position
    let best = null
    for (const e of this.living()) {
      const ok = kind === 'player' ? e.type === 'player' && (!name || e.username === name)
        : kind === 'hostile' ? e.type !== 'player' && D.hostile.has(e.name)
          : e.type !== 'player' && e.name === kind
      if (!ok) continue
      const d = e.position.distanceTo(me)
      if (d < 64 && (!best || d < best[0])) best = [d, e.id]
    }
    return best ? best[1] : null
  }

  resolve (v) {
    if (v.pos) return { pos: this.rel(v.pos) }
    if (v.place) { const p = this.placePos(v.place); if (!p) fail('no_target_known', `no place @${v.place}`); return { pos: p } }
    if (v.entity) {
      const id = this.nearestMob(v.entity, v.ref)
      if (id == null) fail('no_target_known', `no ${v.entity} nearby`)
      return { mob: id }
    }
    if (v.ref && v.i != null) {
      if (v.ref === 'b') { const x = this.obsBlocks[v.i]; if (!x) fail('invalid', `no $b${v.i}`); return { pos: x[0] } }
      if (v.ref === 'e') {
        const id = this.obsEnts[v.i]
        const e = id != null ? this.bot.entities[id] : null
        if (!e) fail('no_target_known', `$e${v.i} is gone`)
        return e.name === 'item' ? { drop: id } : { mob: id }
      }
      const c = this.chests[v.i]; if (!c) fail('invalid', `no $c${v.i}`); return { pos: c }
    }
    const n = v.name ?? v.tag
    if (n != null) {
      const tag = v.tag != null
      if (!tag && ['front', 'below', 'above'].includes(n)) return { pos: this.facingPos(n) }
      if (!tag && (D.mobInfo.has(n) || D.names.mobs.includes(n) || n === 'hostile')) {
        const id = this.nearestMob(n, null)
        if (id == null) fail('no_target_known', `no ${n} nearby`)
        return { mob: id }
      }
      const ids = D.blocksOf(n, tag)
      if (ids.length) { const f = this.findBlocks(this.me(), ids, 32, 1); if (f.length) return { pos: f[0] } }
      const its = new Set(D.itemsOf(n, tag))
      const me = this.bot.entity.position
      const dr = this.drops().filter(e => its.has(this.dropName(e))).sort((a, b) => a.position.distanceTo(me) - b.position.distanceTo(me))[0]
      if (dr) return { drop: dr.id }
      fail('no_target_known', `no ${tag ? 'tag:' : ''}${n} known nearby`)
    }
    fail('invalid', 'bad target')
  }

  targetPos (t) {
    if (t.pos) return t.pos
    const e = this.bot.entities[t.mob ?? t.drop]
    return e ? arr(e.position) : null
  }

  // ================================================================== movement
  async goto (goal, within, { lookAt = false, exact = false, allowDigFallback = true, digCapMs = 6000 } = {}) {
    if (exact && pkey(this.me()) === pkey(goal)) return
    if (!lookAt && !exact && bdist(this.me(), goal) <= within) return
    const g = lookAt ? new goals.GoalLookAtBlock(v3(goal), this.bot.world, { reach: within })
      : exact ? new goals.GoalBlock(goal[0], goal[1], goal[2])
      : new goals.GoalNear(goal[0], goal[1], goal[2], Math.max(within + 0.5, 1))
    if (lookAt && g.isEnd(this.bot.entity.position.floored())) return
    const cap = 10000 + bdist(this.me(), goal) * 700
    const prevDig = this.mv.canDig
    const prevDontFlow = this.mv.dontCreateFlow
    const isOk = () => {
      const d = bdist(this.me(), goal)
      return lookAt ? g.isEnd(this.bot.entity.position.floored()) || d <= within : exact ? d < 0.5 : d <= within + 1
    }
    let err = null
    try {
      const tryNoDig = this.sky() || !allowDigFallback || !prevDig
      this.mv.canDig = !tryNoDig
      await this.pathGoto(g, cap, e => { err = e }, goal)
      await sleep(50)
      let ok = isOk()
      if (!ok && tryNoDig && allowDigFallback) {
        this.mv.canDig = true
        if (this.inWater()) this.mv.dontCreateFlow = false
        await this.pathGoto(g, Math.min(cap, digCapMs), e => { err = e }, goal)
        await sleep(50)
        ok = isOk()
      }
      if (!ok) { this.log({ goto_fail: goal, me: this.me(), pos: this.bot.entity.position, err: String(err) }); fail('no_path', `no path to (${goal.join(',')})`) }
    } finally {
      this.mv.canDig = prevDig
      this.mv.dontCreateFlow = prevDontFlow
    }
    this.explored.add(`${this.me()[0] >> 4},${this.me()[2] >> 4}`)
  }

  inWater () {
    const e = this.bot.entity
    if (e && e.isInWater) return true
    const m = this.me()
    return this.blockName(m) === 'water' || this.blockName([m[0], m[1] + 1, m[2]]) === 'water'
  }

  safeAir () {
    if (!this.inWater()) return 20
    return Math.max(0, Math.min(20, Math.round(this.bot.oxygenLevel ?? 20)))
  }

  // pathfinder.goto capped at `cap` ms, with multi-stage stuck-in-water recovery
  // (swim_up -> forward toward goal -> perpendicular shore escapes +/-90°) and halts checked
  async pathGoto (g, cap, onErr, goalPos = null) {
    let timer, watch, nudgeTimer
    let done = false
    let lastAnchor = this.bot.entity ? this.bot.entity.position.clone() : null
    let lastMoveAt = Date.now()
    let waterStage = 0
    const capP = new Promise(resolve => {
      timer = setTimeout(() => { onErr(new Error('took too long')); try { this.bot.pathfinder.stop() } catch {}; resolve() }, cap)
      watch = setInterval(() => {
        if (done || !this.bot.entity) return
        const p = this.bot.entity.position
        const horiz = lastAnchor ? Math.hypot(p.x - lastAnchor.x, p.z - lastAnchor.z) : 0
        if (horiz >= 0.75) { lastAnchor = p.clone(); lastMoveAt = Date.now(); waterStage = 0; return }
        if (!this.inWater()) { lastMoveAt = Date.now(); lastAnchor = p.clone(); waterStage = 0; return }
        const idleMs = Date.now() - lastMoveAt
        const headInWater = this.blockName([this.me()[0], this.me()[1] + 1, this.me()[2]]) === 'water'
        if (this.safeAir() < 15 || headInWater) {
          try { this.bot.setControlState('jump', true) } catch {}
        }
        if (idleMs < 2500) return
        const dx = goalPos ? (goalPos[0] + 0.5 - p.x) : 0
        const dz = goalPos ? (goalPos[2] + 0.5 - p.z) : -1
        const len = Math.max(Math.hypot(dx, dz), 0.01)
        const [ux, uz] = [dx / len, dz / len]
        // Stage 0: swim_up burst to clear submerged overhangs/ledges
        if (waterStage === 0 && headInWater) {
          waterStage = 1
          lastMoveAt = Date.now()
          this.log({ water_escape: 'swim_up', me: this.me(), oxygen: this.safeAir() })
          try {
            this.bot.setControlState('jump', true)
            nudgeTimer = setTimeout(() => {
              if (done) return
              try {
                if (this.safeAir() >= 16 && this.blockName([this.me()[0], this.me()[1] + 1, this.me()[2]]) !== 'water') {
                  this.bot.setControlState('jump', false)
                }
              } catch {}
            }, 900)
          } catch {}
          return
        }
        // Stages 1..3: forward toward goal, then perpendicular shore-escape angles (+90°, -90°)
        const escapeAngles = [0, Math.PI / 2, -Math.PI / 2]
        const idx = waterStage === 0 ? 0 : waterStage - 1
        if (idx < escapeAngles.length) {
          const ang = escapeAngles[idx]
          const c = Math.cos(ang), s = Math.sin(ang)
          const ex = ux * c - uz * s
          const ez = ux * s + uz * c
          waterStage = idx + 2
          lastMoveAt = Date.now()
          this.log({ water_escape: idx === 0 ? 'goal_nudge' : (ang > 0 ? 'shore_left' : 'shore_right'), stage: idx, me: this.me() })
          try {
            this.bot.setControlState('jump', true)
            this.bot.setControlState('forward', true)
            this.bot.lookAt(v3([p.x + ex * 4, p.y + 1.6, p.z + ez * 4]), true).catch(() => {})
            nudgeTimer = setTimeout(() => {
              if (done) return
              try {
                if (this.safeAir() >= 16) this.bot.setControlState('jump', false)
                this.bot.setControlState('forward', false)
              } catch {}
            }, 900)
          } catch {}
          return
        }
        onErr(new Error('stuck_in_water'))
        try { this.bot.pathfinder.stop(); this.bot.setControlState('jump', false); this.bot.setControlState('forward', false) } catch {}
        resolve()
      }, 500)
    })
    try {
      await this.guard(Promise.race([this.bot.pathfinder.goto(g).catch(onErr), capP]))
    } finally {
      done = true
      clearTimeout(timer)
      clearInterval(watch)
      clearTimeout(nudgeTimer)
      try {
        this.bot.setControlState('forward', false)
        if (this.safeAir() >= 18) this.bot.setControlState('jump', false)
      } catch {}
    }
  }

  async approach (t, within) {
    for (let k = 0; k < 4; k++) {
      const p = this.targetPos(t)
      if (!p) fail('no_target_known', 'target gone')
      if (bdist(this.me(), p) <= within + 0.5) return
      await this.goto(p, within)
      if (!t.mob) return
    }
  }

  async pickupNear (r, { waitMs = 350, wantItems = null } = {}) {
    await sleep(waitMs)   // drops spawn a few ticks after the block breaks
    const skip = new Set()
    const highTries = new Map()
    const want = wantItems && wantItems.length ? new Set(wantItems) : null
    const prevDig = this.mv.canDig
    let collected = 0
    this.mv.canDig = false   // walk to drops, never dig for them (the simulator collects without digging)
    try {
      for (let k = 0; k < 10; k++) {
        this.check()
        const me = this.bot.entity.position
        const near = this.drops().filter(e => !skip.has(e.id) && e.position.distanceTo(me) <= r + 0.5).sort((a, b) => {
          const aw = want && want.has(this.dropName(a)) ? 0 : 1
          const bw = want && want.has(this.dropName(b)) ? 0 : 1
          if (aw !== bw) return aw - bw
          return a.position.distanceTo(me) - b.position.distanceTo(me)
        })
        if (process.env.M2X_TRACE) this.log({ pickup: r, me: arr(me), drops: this.drops().map(e => [this.dropName(e), arr(e.position), +e.position.distanceTo(me).toFixed(2), skip.has(e.id)]) })
        if (!near.length) break
        const e = near[0]
        if (Math.abs(e.velocity?.y ?? 0) > 0.05 || e.position.y > me.y + 1.8) {
          const tries = (highTries.get(e.id) || 0) + 1
          highTries.set(e.id, tries)
          if (tries >= 3) { skip.add(e.id); continue }
          await sleep(300)
          continue
        }
        const d = e.position.distanceTo(me)
        const isWanted = !!(want && want.has(this.dropName(e)))
        const canMicroDig = isWanted && d <= 3.5 && Math.abs(e.position.y - me.y) <= 1.8
        try {
          if (canMicroDig) {
            this.mv.canDig = prevDig
            try {
              await this.goto(arr(e.position), 1.1, { allowDigFallback: true, digCapMs: 2000 })
            } finally {
              this.mv.canDig = false
            }
          } else {
            await this.goto(arr(e.position), 1.1, { allowDigFallback: false })
          }
        } catch (x) { if (x instanceof Halt && x.kind !== 'fail') throw x; skip.add(e.id); continue }
        await sleep(250)
        if (!e.isValid || !this.bot.entities[e.id]) collected++
      }
    } finally { this.mv.canDig = prevDig }
    const me = this.bot.entity.position
    const remaining = this.drops().filter(e => e.position.distanceTo(me) <= r + 0.5 && (!want || want.has(this.dropName(e)))).length
    return { collected, skipped: skip.size, remaining }
  }

  // ================================================================== running segments
  async runSegment (ast) {
    const seg = ast.seg
    if (seg === 'act') return this.runAct(ast.stmt, ast.expect)
    if (seg === 'q') { const text = this.query(ast.stmt); return { status: 'ok', dur: 0, cause: null, note: text, items: [], hp: 0, events: [], failed_expect: [], res: `<res q> ${text}` } }
    if (seg === 'meta') {
      try { const note = this.meta(ast.stmt); this.checkMilestones(); return this.simple('ok', note) } catch (e) { return this.invalid(e.message ?? String(e)) }
    }
    if (seg === 'say') {
      const t = ast.text
      if (ast.to) this.bot.chat(`/msg ${ast.to} ${t}`); else this.bot.chat(t)
      this.chat.push(ast.to ? `@${ast.to} ${t}` : t)
      return this.simple('ok')
    }
    return this.simple('ok')
  }

  simple (status, note = '') { return { status, dur: 0, cause: null, note, items: [], hp: 0, events: [], failed_expect: [], res: '' } }
  invalid (e) { return { status: 'failed', dur: 0, cause: 'invalid', note: e, items: [], hp: 0, events: [], failed_expect: [], res: `<res> invalid 0s | ${e}` } }

  async runAct (stmt, expect) {
    const before = this.invCounts()
    const hp0 = Math.ceil(this.bot.health)
    const t0 = this.now()
    const ev0 = this.events.length
    const conds = expect?.conds ?? []
    const bases = conds.map(c => { const b = []; this.collectRel(c, b); return b })
    this.idle = false
    this.hurtFlag = false
    // a message that arrived while the brain was thinking (bot idle) halts this action at once: without it the
    // action chosen before the message ran to the end (a 1-min chop) and the bot answered one action late
    this.chatFlag = this.chatHalt && this.heard.length > 0
    this.progress = 0
    this.probeN = 0
    this.probeLog = []
    this.probeEv0 = this.events.length
    this.died = null
    const old = this.deadline
    const oldExpectWithin = this.activeExpectWithin
    this.activeExpectWithin = expect?.within ?? null
    const hasBuild = s => Boolean(s && ((s.op === 'call' && s.verb === 'build') || (s.op === 'seq' && s.body?.some(hasBuild)) || (s.op === 'if' && (hasBuild(s.then) || hasBuild(s.else))) || (s.op === 'repeat' && hasBuild(s.body))))
    const hasMineOrChop = s => Boolean(s && ((s.op === 'call' && (s.verb === 'mine' || s.verb === 'chop')) || (s.op === 'seq' && s.body?.some(hasMineOrChop)) || (s.op === 'if' && (hasMineOrChop(s.then) || hasMineOrChop(s.else))) || (s.op === 'repeat' && hasMineOrChop(s.body))))
    const minDeadlineSec = hasMineOrChop(stmt) ? 35 : 20
    const maxSec = (typeof this.activeExpectWithin === 'number' && Number.isFinite(this.activeExpectWithin) && !hasBuild(stmt))
      ? Math.max(minDeadlineSec, Math.min(300, this.activeExpectWithin + 10))
      : 20 * 60
    this.deadline = t0 + maxSec * 20   // enforce expect.within + 10s (clamped 20/35..300s); vBuild keeps its own deadline
    let r = null
    try { await this.exec(stmt) } catch (e) { r = e }
    this.stopAll()
    await sleep(200)   // let the last inventory / health updates arrive
    this.deadline = old
    this.activeExpectWithin = oldExpectWithin
    this.untils = []
    this.idle = true
    let status, cause = null, note = ''
    if (!r || (r instanceof Halt && r.kind === 'until')) status = 'ok'
    else if (!(r instanceof Halt)) { status = this.progress > 0 ? 'partial' : 'failed'; cause = 'server_refused'; note = String(r.message || r).slice(0, 120); this.log({ err: String(r.stack || r) }) }
    else if (r.kind === 'died') { status = 'failed'; cause = 'died'; note = `killed by ${r.note}` }
    else if (r.kind === 'interrupted') { status = 'interrupted'; cause = r.note === 'danger' ? 'danger' : 'interrupted'; note = r.note === 'wake' ? '' : r.note }
    else if (r.kind === 'timeout') { status = this.progress > 0 ? 'partial' : 'failed'; cause = 'timeout' }
    else { status = this.progress > 0 && r.cause !== 'invalid' ? 'partial' : 'failed'; cause = r.cause; note = r.note }
    if (cause === 'died') await this.waitRespawn()
    this.lastOk = status === 'ok'
    // Do not emit failed_expect (<ev> surprise) when cleanly halted by player chat so chat replies are never hijacked.
    const failed = (status === 'interrupted' && cause !== 'danger')
      ? []
      : conds.map((c, i) => this.eval(c, bases[i], { k: 0 }) ? -1 : i).filter(i => i >= 0)
    const after = this.invCounts()
    const items = []
    for (const [n, k] of after) { const d = k - (before.get(n) || 0); if (d) items.push([n, d]) }
    for (const [n, k] of before) if (!after.has(n)) items.push([n, -k])
    items.sort((a, b) => ((a[1] < 0) - (b[1] < 0)) || (Math.abs(b[1]) - Math.abs(a[1])) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    const dur = (this.now() - t0) / 20
    const hp = cause === 'died' ? -hp0 : Math.ceil(this.bot.health) - hp0
    let res = `<res> ${status} ${fmtDur(dur)}`
    if (cause) res += ` ${cause}`
    if (items.length) res += ' | ' + items.map(([n, k]) => `${k > 0 ? '+' : '-'}${n} ${Math.abs(k)}`).join(', ')
    if (hp) res += ` | hp ${hp > 0 ? '+' : ''}${hp}`
    if (note) res += ` | ${note}`
    this.checkMilestones()
    return { status, dur, cause, note, items, hp, events: this.events.slice(ev0), failed_expect: failed, res }
  }

  async waitRespawn () {
    try { if (typeof this.bot.respawn === 'function') this.bot.respawn() } catch {}
    for (let k = 0; k < 80 && (!this.bot.entity || this.bot.health <= 0); k++) {
      if (k > 0 && k % 15 === 0) {
        try { if (typeof this.bot.respawn === 'function') this.bot.respawn() } catch {}
      }
      await sleep(100)
    }
    await sleep(500)
    this.lastHealth = this.bot.health
  }

  async withUntil (until, f) {
    if (!until) return f()
    const id = ++this.untilId
    const base = []
    this.collectRel(until, base)
    if (this.eval(until, base, { k: 0 })) return
    this.untils.push([id, until, base])
    try { await f() } catch (e) {
      if (e instanceof Halt && e.kind === 'until' && e.note === id) return
      throw e
    } finally { this.untils = this.untils.filter(u => u[0] !== id) }
  }

  async exec (s) {
    switch (s.op) {
      case 'call': return this.withUntil(s.until, () => this.callTimeout(s.verb, s.args || {}))
      case 'seq': return this.withUntil(s.until, async () => {
        this._inSeq++
        try { for (const st of s.body) await this.exec(st) } finally { this._inSeq-- }
      })
      case 'if': {
        const base = []; this.collectRel(s.cond, base)
        if (this.eval(s.cond, base, { k: 0 })) return this.exec(s.then)
        if (s.else) return this.exec(s.else)
        return
      }
      case 'repeat': for (let i = 0; i < s.n; i++) await this.exec(s.body); return
      case 'routine': {
        const r = this.routines.get(s.name)
        if (!r) fail('invalid', `unknown routine ${s.name}`)
        return this.exec(r)
      }
      case 'blueprint': fail('invalid', 'blueprint belongs in <meta>')
    }
    fail('invalid', `bad statement ${s.op}`)
  }

  async callTimeout (verb, a) {
    const t = num(a.timeout)
    if (t == null) return this.call(verb, a)
    const old = this.deadline
    const dl = this.now() + t * 20
    this.deadline = old == null ? dl : Math.min(old, dl)
    try { return await this.call(verb, a) } catch (e) {
      if (e instanceof Halt && e.kind === 'timeout' && (old == null || this.now() < old)) {
        if (this.progress > 0) fail('timeout')
      }
      throw e
    } finally { this.deadline = old }
  }

  // ================================================================== verbs
  async call (verb, a) {
    const prevVerb = this.activeVerb
    this.activeVerb = verb
    try {
      return await this._callVerb(verb, a)
    } finally {
      this.activeVerb = prevVerb
    }
  }

  async _callVerb (verb, a) {
    this.check()
    switch (verb) {
      case 'goto': return this.vGoto(a)
      case 'come_to': {
        if (!a.to) fail('invalid', 'come_to needs a player')
        return this.approach(this.resolve(a.to), num(a.dist) ?? 2)
      }
      case 'follow': return this.vFollow(a)
      case 'flee': return this.vFlee(a.from, a)
      case 'avoid': return this.vFlee(a.target, a)
      case 'retreat': return a.to ? this.approach(this.resolve(a.to), 2) : this.vFlee({ name: 'hostile' }, a)
      case 'explore': return this.vExplore(a)
      case 'wander': return this.vWander(a)
      case 'mine': return this.vMine(a)
      case 'chop': return this.vChop(a)
      case 'dig': { for (const q of this.posset(a.area)) if (await this.mineAt(q, null)) this.progress++; return }
      case 'break': {
        let any = false
        for (const q of this.posset(a.at)) if (await this.mineAt(q, null)) { this.progress++; any = true }
        if (!any) fail('no_target_known', 'nothing to break')
        return
      }
      case 'collect': return this.vCollect(a)
      case 'strip_mine': { const [dx, dz] = this.dirOf(a); await this.tunnel(dx, dz, nArg(a, 'len', 16)); this.progress++; return }
      case 'branch_mine': return this.vBranch(a)
      case 'descend': return this.vDescend(a)
      case 'ascend': return this.vAscend(a)
      case 'pillar_up': return this.vPillar(a)
      case 'bridge': return this.vBridge(a)
      case 'swim_up': return this.vSwimUp()
      case 'craft': return this.vCraft(a)
      case 'smelt': case 'blast': case 'smoke': return this.vSmelt(verb, a)
      case 'place': return this.vPlace(a)
      case 'build': return this.vBuild(a)
      case 'attack': case 'fight': return this.vFight(a, verb === 'attack')
      case 'eat': return this.vEat(a)
      case 'sleep': case 'set_spawn': return this.vSleep(a, verb === 'set_spawn')
      case 'equip': return this.vEquip(a)
      case 'equip_best': await this.equipBest(); return this.spend(0.3)
      case 'drop': return this.vDrop(a)
      case 'toss_junk': return this.vToss(a)
      case 'store': return this.vStore(a)
      case 'take': return this.vTake(a)
      case 'sort': return this.spend(1.0)
      case 'give': return this.vGive(a)
      case 'say': case 'whisper': {
        const t = a.text?.text ?? ''
        if (verb === 'whisper' && a.to) this.bot.chat(`/msg ${a.to.ref ?? a.to.entity} ${t}`); else this.bot.chat(t)
        this.chat.push(t)
        return
      }
      case 'wait': return this.spend(num(a.dur) ?? 5)
      case 'stop': return this.spend(0.1)
      case 'look': {
        if (a.target) { const p = this.targetPos(this.resolve(a.target)); if (p) await this.bot.lookAt(v3(p).offset(0.5, 0.5, 0.5)) }
        return this.spend(0.1)
      }
      case 'fish': return this.vFish(a)
      case 'enter_portal': return this.vEnterPortal(a)
      case 'barter': return this.vBarter(a)
      case 'recover_death': return this.vRecoverDeath(a)
      case 'use': case 'throw_eye': case 'plant': case 'harvest': case 'bonemeal':
      case 'breed': case 'feed': case 'shear': case 'milk': case 'lead': case 'tame':
      case 'shoot': case 'shield': case 'water_bucket_save': case 'extinguish':
        return runActivity(this, verb, a, interactionArgs)
      case 'stonecut': case 'smith': case 'enchant': case 'repair': case 'brew': case 'trade':
        return runStation(this, verb, a, interactionArgs)
    }
    fail('invalid', `${verb} is not supported by the executor yet`)
  }

  async vGoto (a) {
    if (!a.target) fail('invalid', 'goto needs a target')
    const t = this.resolve(a.target)
    const within = num(a.dist) ?? (t.mob ? 2 : 1)
    await this.approach(t, within)
    if (t.drop) await this.pickupNear(2)
  }

  async vFollow (a) {
    if (!a.target) fail('invalid', 'follow needs a target')
    const t = this.resolve(a.target)
    const within = num(a.dist) ?? 3
    const old = this.deadline
    const end = this.now() + 20 * 60
    if (a.timeout == null) this.deadline = old == null ? end : Math.min(old, end)
    try {
      for (;;) { await this.approach(t, within); await this.spend(1) }
    } catch (e) {
      if (e instanceof Halt && e.kind === 'timeout' && (old == null || this.now() < old)) return
      throw e
    } finally { this.deadline = old }
  }

  async vFlee (from, a) {
    if (!from) fail('invalid', 'flee needs a target')
    const t = this.resolve(from)
    const want = num(a.dist) ?? 16
    let src = this.targetPos(t)
    const me = this.me()
    // If specific target is gone or already far, still flee if another same-level hostile is dangerously close
    if (!src || bdist(me, src) >= want) {
      const alt = this.nearestSameLevelHostile(Math.min(want, 15))
      if (!alt) return
      src = alt
    }
    const cur = bdist(me, src)
    if (cur >= want) return
    let vx = me[0] - src[0], vz = me[2] - src[2]
    const l = Math.max(Math.hypot(vx, vz), 0.01); vx /= l; vz /= l
    const prevDig = this.mv.canDig
    const prevDrop = this.mv.maxDropDown
    this.mv.canDig = false
    this.mv.maxDropDown = 3
    try {
      // Try clean open-ground sprint first across progressively shorter radii so we never dig 50-block tunnels
      for (const targetRun of [Math.min(want - cur + 4, 22), Math.min(want - cur + 2, 14), 8]) {
        if (targetRun <= 2) continue
        for (const ang of [0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, 2.3, -2.3]) {
          const [c, s] = [Math.cos(ang), Math.sin(ang)]
          const [dx, dz] = [vx * c - vz * s, vx * s + vz * c]
          const gx = me[0] + Math.trunc(dx * targetRun), gz = me[2] + Math.trunc(dz * targetRun)
          try { await this.gotoXZ(gx, gz, 3); return } catch (e) {
            if (!(e instanceof Halt && e.kind === 'fail' && e.cause === 'no_path')) throw e
          }
        }
      }
      // Last resort (sealed cave): allow digging a short 8-block escape
      this.mv.canDig = true
      for (const ang of [0, 1.0, -1.0, 2.0, -2.0]) {
        const [c, s] = [Math.cos(ang), Math.sin(ang)]
        const [dx, dz] = [vx * c - vz * s, vx * s + vz * c]
        const gx = me[0] + Math.trunc(dx * 10), gz = me[2] + Math.trunc(dz * 10)
        try { await this.gotoXZ(gx, gz, 3); return } catch (e) {
          if (!(e instanceof Halt && e.kind === 'fail' && e.cause === 'no_path')) throw e
        }
      }
    } finally {
      this.mv.canDig = prevDig
      this.mv.maxDropDown = prevDrop
    }
    fail('no_path', 'nowhere to run')
  }

  async gotoXZ (gx, gz, within) {
    const g = new goals.GoalNearXZ(gx, gz, within)
    const cap = 10000 + Math.hypot(gx - this.me()[0], gz - this.me()[2]) * 700
    let err = null
    await this.pathGoto(g, cap, e => { err = e })
    const me = this.me()
    if (Math.hypot(gx - me[0], gz - me[2]) > within + 1) fail('no_path', `no path to (${gx},~,${gz})`)
    this.explored.add(`${me[0] >> 4},${me[2] >> 4}`)
  }

  async vExplore (a) {
    const r = nArg(a, 'radius', 48)
    const dirs = [['north', 0, -1], ['south', 0, 1], ['east', 1, 0], ['west', -1, 0]]
    const want = asName(a.dir)
    const [cx, cz] = [this.me()[0] >> 4, this.me()[2] >> 4]
    const order = dirs.filter(d => !want || want === d[0]).map(([, dx, dz]) => {
      let seen = 0
      for (let k = 1; k <= Math.floor(r / 16) + 1; k++) if (this.explored.has(`${cx + dx * k},${cz + dz * k}`)) seen++
      return [seen * 100 + Math.random() * 50, dx, dz]
    }).sort((p, q) => p[0] - q[0])
    for (const [, dx, dz] of order) {
      const me = this.me()
      try { await this.gotoXZ(me[0] + dx * r, me[2] + dz * r, 8); this.progress++; return } catch (e) {
        if (!(e instanceof Halt && e.kind === 'fail' && e.cause === 'no_path')) throw e
        if (bdist(this.me(), me) > r / 2) { this.progress++; return }   // got far enough that way
      }
    }
    fail('no_path', 'could not explore that way')
  }

  async vWander (a) {
    const r = nArg(a, 'radius', 8)
    const me = this.me()
    const rnd = () => Math.floor(Math.random() * (2 * r + 1)) - r
    try { await this.gotoXZ(me[0] + rnd(), me[2] + rnd(), 3) } catch (e) { if (!(e instanceof Halt && e.kind === 'fail')) throw e; await this.spend(1) }
  }

  // ------------------------------------------------------------------ gathering
  targetBlocks (v) {
    if (!v) fail('invalid', 'mine needs a block')
    if (v.name) {
      const b = D.blocksOf(v.name, false)
      if (!b.length) {
        if (D.items.has(v.name)) {
          const src = [...D.blocks.values()].filter(x => D.isOre(x.name) && x.drops.some(d => d[0] === v.name)).map(x => x.name)
          if (src.length) return [src, null]
        }
        fail('invalid', `${v.name} is not a block`)
      }
      return [b, null]
    }
    if (v.tag) return [D.blocksOf(v.tag, true), null]
    if (v.ref === 'b') { const x = this.obsBlocks[v.i]; if (!x) fail('invalid', `no $b${v.i}`); return [[x[1]], x[0]] }
    if (v.pos) { const p = this.rel(v.pos); return [[this.blockName(p)], p] }
    fail('invalid', 'mine needs a block')
  }

  // Walk to and break the block at q with the best tool; collects the drops. false = nothing there.
  async mineAt (q, toolKw, { pickup = true } = {}) {
    this.lastMineMiss = null
    const b = this.blockName(q)
    if (D.isAir(b) || D.isLiquid(b)) return false
    const tool = toolKw && this.count1(toolKw) > 0 ? toolKw : D.bestTool(b, this.toolNames())
    const info = D.blocks.get(b)
    if (info && !D.canHarvest(b, tool) && info.drops.length) fail('tool_too_weak', `${b} needs ${info.harvest.slice().sort((p, q) => tier(p) - tier(q))[0]}`)
    if (info && (!info.diggable || info.hardness < 0)) fail('invalid', `${b} is unbreakable`)
    const expectedDrops = (info?.drops ?? []).filter(d => d[1] >= 1 && d[2] > 0).map(d => d[0])
    // approach closer (<=2.5m) when feasible to reduce drop_uncollected; fallback to <=4.5m reach
    const eye = this.bot.entity.position.offset(0, this.bot.entity.eyeHeight ?? 1.62, 0)
    const dist = eye.distanceTo(v3(q).offset(0.5, 0.5, 0.5))
    if (dist > 3.2) {
      try {
        await this.goto(q, 2.5, { lookAt: true })
      } catch (e) {
        if (e instanceof Halt && e.kind === 'fail' && e.cause === 'no_path' && dist <= 4.5) {
          // still within server reach; proceed without blocking dig
        } else if (dist > 4.5) {
          throw e
        }
      }
    }
    const b2 = this.blockName(q)
    if (b2 !== b) return !D.isAir(b) && D.isAir(b2)
    const dropBefore = new Map(expectedDrops.map(it => [it, this.count1(it)]))
    if (tool) await this.hold(tool)
    // brief velocity settle (<=400ms) to avoid Digging aborted from moving mid-tick
    for (let k = 0; k < 8; k++) {
      const v = this.bot.entity.velocity
      if (!v || (Math.abs(v.x) < 0.05 && Math.abs(v.z) < 0.05 && this.bot.entity.onGround)) break
      await sleep(50)
    }
    const blk = this.bot.blockAt(v3(q))
    try {
      await this.guard(this.bot.dig(blk, true))
    } catch (digErr) {
      if (digErr instanceof Halt || !/Digging aborted/i.test(String(digErr?.message || digErr))) throw digErr
      await sleep(150)
      const blkRetry = this.bot.blockAt(v3(q))
      if (blkRetry && !D.isAir(blkRetry.name)) await this.guard(this.bot.dig(blkRetry, true))
    }
    if (!D.isAir(this.blockName(q)) && this.blockName(q) === b) fail('server_refused', `could not break ${b}`)
    await this.settle()
    if (pickup) {
      const p1 = await this.pickupNear(5, { waitMs: 350, wantItems: expectedDrops })
      if (expectedDrops.length) {
        let gained = expectedDrops.reduce((s, it) => s + Math.max(0, this.count1(it) - (dropBefore.get(it) || 0)), 0)
        if (gained === 0) {
          const p2 = await this.pickupNear(7, { waitMs: 500, wantItems: expectedDrops })
          gained = expectedDrops.reduce((s, it) => s + Math.max(0, this.count1(it) - (dropBefore.get(it) || 0)), 0)
          if (gained === 0) {
            const invFull = this.freeSlots() === 0 && !this.canFitAny(expectedDrops)
            this.lastMineMiss = {
              kind: invFull ? 'inventory_full' : 'drop_uncollected',
              block: b,
              expected: expectedDrops,
              pos: q,
              unreached: p2.skipped + p2.remaining,
            }
            this.log({ mine_drop_miss: this.lastMineMiss, p1, p2 })
          }
        }
      }
    }
    return true
  }

  // like the simulator's settle(): when the block under the feet is gone, the fall (and its damage) belongs to this action
  async settle () {
    const e = this.bot.entity
    const [x, y, z] = this.me()
    if (!D.passable(this.blockName([x, y - 1, z])) || D.isLiquid(this.blockName([x, y - 1, z]))) return
    await this.spend(0.15)
    for (let k = 0; k < 60 && !e.onGround && !e.isInWater; k++) await this.spend(0.05)
    await this.spend(0.15)   // fall damage arrives a tick after landing
  }

  async vMine (a) {
    const [ids, fixed] = this.targetBlocks(a.block)
    let n = fixed ? 1 : Math.max(nArg(a, 'n', 1), 1)
    n = Math.min(n, nArg(a, 'max', Infinity))
    const tool = itemIds(a.tool)[0] ?? null
    const center = a.near ? (this.targetPos(this.resolve(a.near)) ?? this.me()) : null
    const skip = new Set()
    let done = 0, fails = 0, dropMisses = 0, lastMiss = null
    while (done < n) {
      let q = fixed
      if (!q) {
        const cand = this.findBlocks(center ?? this.me(), ids, 32, 64).filter(p => !skip.has(pkey(p)))
        if (!cand.length) fail('no_target_known', `no more ${valLabel(a.block)} within 32`)
        q = cand[0]
      }
      try {
        if (await this.mineAt(q, tool)) {
          done++
          const miss = this.lastMineMiss
          if (miss?.kind === 'inventory_full') {
            fail('inventory_full', `inventory full after mining ${miss.block} at (${q.join(',')})`)
          } else if (miss) {
            dropMisses++
            lastMiss = miss
          } else {
            this.progress++
          }
        } else {
          if (fixed) fail('no_target_known', 'nothing to mine there')
          skip.add(pkey(q))
        }
      } catch (e) {
        if (e instanceof Halt && e.kind === 'fail' && e.cause === 'no_path' && !fixed && fails < 4) { fails++; skip.add(pkey(q)) } else throw e
      }
    }
    if (dropMisses > 0 && lastMiss) {
      const detail = `drop_uncollected: ${lastMiss.expected.join('/')} from ${lastMiss.block} (collected ${this.progress}/${n}, ${dropMisses}/${n} uncollected)`
      if (this.progress > 0) {
        this.events.push(`partial_mine ${this.progress}/${n} uncollected=${dropMisses}`)
        fail('unreachable', detail)
      }
      fail('unreachable', detail)
    }
  }

  async vChop (a) {
    let logs
    if (a.species?.name) logs = D.blocksOf(a.species.name.replace(/_log$/, '') + '_log', false)
    else if (a.species?.tag) logs = D.blocksOf(a.species.tag, true)
    else logs = [...D.blocks.keys()].filter(b => D.isLog(b) && !b.endsWith('_stem'))
    const n = Math.max(nArg(a, 'n', 1), 1)
    const skip = new Set()
    let misses = 0
    for (let k = 0; k < n;) {
      let start
      if (a.at?.ref === 'b') { const x = this.obsBlocks[a.at.i]; if (!x) fail('invalid', `no $b${a.at.i}`); start = x[0] } else {
        // logs the bot placed (tower pillars...) are its base, not trees (same as sim)
        const cand = this.findBlocks(this.me(), logs, 32, 32).filter(p => !skip.has(pkey(p)) && !this.placed.has(pkey(p)))
        if (!cand.length) fail('no_target_known', 'no tree within 32')
        start = cand[0]
      }
      const b = this.blockName(start)
      if (!D.isLog(b)) fail('no_target_known', 'no log there')
      const base = [...start]
      while (this.blockName([base[0], base[1] - 1, base[2]]) === b) base[1]--
      const trunk = [base]
      const top = [...base]
      while (this.blockName([top[0], top[1] + 1, top[2]]) === b && trunk.length < 30) { top[1]++; trunk.push([...top]) }
      for (const q of trunk) skip.add(pkey(q))
      let got = 0
      for (const q of trunk) {
        try { if (await this.mineAt(q, null)) got++ } catch (e) {
          if (e instanceof Halt && e.kind === 'fail' && e.cause === 'no_path') break
          throw e
        }
      }
      if (!got) {   // enclosed / out-of-reach tree: try the next one (a few times), like the sim
        if (a.at || ++misses >= 4) fail('unreachable', 'could not reach the trunk')
        continue
      }
      k++
      this.progress++
    }
  }

  posset (v) {
    if (!v) return [this.facingPos('front')]
    if (v.pos) return [this.rel(v.pos)]
    if (v.box) {
      const [a, b] = v.box.map(p => this.rel(p.pos))
      const out = []
      for (let y = Math.max(a[1], b[1]); y >= Math.min(a[1], b[1]); y--) {
        for (let z = Math.min(a[2], b[2]); z <= Math.max(a[2], b[2]); z++) for (let x = Math.min(a[0], b[0]); x <= Math.max(a[0], b[0]); x++) out.push([x, y, z])
      }
      if (out.length > 4096) fail('invalid', 'area too large (max 4096 blocks)')
      return out
    }
    if (v.list) return v.list.flatMap(x => this.posset(x))
    if (v.name && ['front', 'below', 'above'].includes(v.name)) return [this.facingPos(v.name)]
    if (v.ref === 'b') { const x = this.obsBlocks[v.i]; if (!x) fail('invalid', `no $b${v.i}`); return [x[0]] }
    const p = this.targetPos(this.resolve(v))
    if (!p) fail('no_target_known')
    return [p]
  }

  async vCollect (a) {
    const ids = new Set(itemIds(a.item))
    const r = nArg(a, 'radius', 16)
    const wantArr = [...ids]
    const countTarget = () => ids.size ? wantArr.reduce((s, it) => s + this.count1(it), 0) : this.invItems().reduce((s, it) => s + it.count, 0)
    let n = 0
    let seenAny = false
    const tried = new Set()
    for (;;) {
      const me = this.bot.entity.position
      const dr = this.drops().filter(e => !tried.has(e.id) && (!ids.size || ids.has(this.dropName(e))) && e.position.distanceTo(me) <= r)
        .sort((p, q) => p.position.distanceTo(me) - q.position.distanceTo(me))[0]
      if (!dr) break
      seenAny = true
      tried.add(dr.id)
      const before = countTarget()
      try {
        await this.goto(arr(dr.position), 1)
      } catch (e) {
        if (e instanceof Halt && e.kind === 'fail') continue
        throw e
      }
      await this.pickupNear(2.5, { wantItems: wantArr.length ? wantArr : null })
      // items thrown by a player can only be picked up after 2 s: wait on top of it
      for (let k = 0; k < 25 && dr.isValid && this.bot.entities[dr.id] && dr.position.distanceTo(this.bot.entity.position) < 1.5; k++) await this.spend(0.1)
      const after = countTarget()
      if (!dr.isValid || !this.bot.entities[dr.id] || after > before) {
        n++; this.progress++
      }
      if (n > 64) break
    }
    if (!seenAny) fail('no_target_known', 'no such item on the ground')
    if (!n) fail('unreachable', 'could not pick up item on the ground')
  }

  dirOf (a) { return ({ south: [0, 1], east: [1, 0], west: [-1, 0] })[asName(a.dir)] ?? [0, -1] }

  // Step onto the next cell of a tunnel/staircase (adjacent, same or ±1 height).
  async stepTo (p) {
    try { await this.goto(p, 0, { exact: true }) } catch (e) {
      if (e instanceof Halt && e.kind === 'fail') fail('unreachable', `could not step to (${p.join(',')})`)
      throw e
    }
  }

  // The bot's own base: blocks it placed, and containers / stations / beds. Tunnels never dig them; stairs
  // (descend / ascend) only spare chests (same as sim).
  isBaseStation (n) { return n === 'chest' || n === 'furnace' || n === 'crafting_table' || n.endsWith('_bed') }
  ownBlock (q) { return this.placed.has(pkey(q)) || this.isBaseStation(this.blockName(q)) }

  // Tunnel `len` blocks 1x2 in (dx,dz), mining ores that touch the tunnel.
  async tunnel (dx, dz, len) {
    const prevDig = this.mv.canDig
    this.mv.canDig = true
    try {
      let ores = 0
      for (let i = 0; i < len; i++) {
        const [x, y, z] = this.me()
        const [nx, nz] = [x + dx, z + dz]
        for (const q of [[nx, y, nz], [nx, y + 1, nz]]) {
          if (this.blockName(q) === 'lava' || this.blockName([q[0], q[1] + 1, q[2]]) === 'lava') fail('danger', 'lava ahead')
          if (!D.passable(this.blockName(q)) && this.ownBlock(q)) fail('unreachable', 'own base block ahead')
          if (!D.passable(this.blockName(q))) await this.mineAt(q, null, { pickup: false })
        }
        if (!D.solid(this.blockName([nx, y - 1, nz]))) {
          // Auto-bridge a 1-block gap using filler blocks from inventory instead of aborting the whole tunnel
          const filler = BRIDGE_BLOCKS.find(b => this.count1(b) > 0)
          if (filler && !D.isLiquid(this.blockName([nx, y - 1, nz]))) {
            try { await this.placeAt([nx, y - 1, nz], filler) } catch {}
          }
          if (!D.solid(this.blockName([nx, y - 1, nz]))) fail('unreachable', 'no floor ahead')
        }
        await this.stepTo([nx, y, nz])
        let here = 0
        for (const [ox, oy, oz] of [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, -1, 0], [0, 2, 0], [1, 1, 0], [-1, 1, 0], [0, 1, 1], [0, 1, -1]]) {
          const q = [nx + ox, y + oy, nz + oz]
          if (D.isOre(this.blockName(q))) {
            try { if (await this.mineAt(q, null, { pickup: false })) here++ } catch (e) { if (!(e instanceof Halt && e.kind === 'fail')) throw e }
          }
        }
        // collect ore drops while still next to them: a drop bouncing in a side pocket is out of reach two steps later
        if (here) { ores += here; await this.pickupNear(2) }
      }
      await this.pickupNear(3)
      return ores
    } finally {
      this.mv.canDig = prevDig
    }
  }

  async vBranch (a) {
    const len = nArg(a, 'len', 24)
    const spacing = Math.max(nArg(a, 'spacing', 3), 2)
    const [dx, dz] = this.dirOf(a)
    for (let walked = 0; walked < len; walked += spacing) {
      await this.tunnel(dx, dz, spacing)
      const back = this.me()
      for (const side of [1, -1]) {
        await this.tunnel(-dz * side, dx * side, 6)
        await this.goto(back, 0, { exact: true })   // back onto the main tunnel cell, else the next segment is offset
      }
      this.progress++
    }
  }

  async vDescend (a) {
    const prevDig = this.mv.canDig
    this.mv.canDig = true
    try {
      const to = num(a.to_y) ?? this.me()[1] - 12
      const shaft = asName(a.mode) === 'shaft'
      // staircase heading: north, unless the first step would dig one of the bot's chests (same as sim)
      let [dx, dz] = [0, -1]
      if (!shaft) {
        const [x, y, z] = this.me()
        for (const [ex, ez] of [[0, -1], [1, 0], [0, 1], [-1, 0]]) {
          if ([[x + ex, y + 1, z + ez], [x + ex, y, z + ez], [x + ex, y - 1, z + ez]].every(q => this.blockName(q) !== 'chest')) { [dx, dz] = [ex, ez]; break }
        }
      }
      while (this.me()[1] > to) {
        const [x, y, z] = this.me()
        const next = shaft ? [x, y - 1, z] : [x + dx, y - 1, z + dz]
        const digs = shaft ? [[x, y - 1, z]] : [[x + dx, y + 1, z + dz], [x + dx, y, z + dz], [x + dx, y - 1, z + dz]]
        for (const q of digs) {
          if (this.blockName(q) === 'lava' || this.blockName([q[0], q[1] - 1, q[2]]) === 'lava') fail('danger', 'lava below')
          if (this.blockName(q) === 'chest') fail('unreachable', 'own chest below')
          if (!D.passable(this.blockName(q))) await this.mineAt(q, null, { pickup: false })
        }
        const below = this.blockName([next[0], next[1] - 1, next[2]])
        if (D.isLiquid(below)) fail('danger', 'liquid below')
        if (shaft) { const t = Date.now(); while (this.me()[1] > next[1] && Date.now() - t < 1500) await this.spend(0.05) } else await this.stepTo(next)
        this.progress++
        if (!D.solid(below)) break   // broke into a cave
      }
      await this.pickupNear(3)
    } finally {
      this.mv.canDig = prevDig
    }
  }

  async vAscend (a) {
    const prevDig = this.mv.canDig
    this.mv.canDig = true
    try {
      const to = num(a.to_y)
      for (let steps = 0; ; steps++) {
        const [x, y, z] = this.me()
        if (to == null ? this.sky() : y >= to) return
        if (steps > 200) fail('timeout')
        for (const q of [[x, y + 2, z], [x, y + 1, z - 1], [x, y + 2, z - 1]]) {
          if (D.isLiquid(this.blockName(q))) fail('danger', 'liquid above')
          if (this.blockName(q) === 'chest') fail('unreachable', 'own chest above')   // only chests: never trapped under the base
          if (!D.passable(this.blockName(q))) await this.mineAt(q, null)
        }
        if (!D.solid(this.blockName([x, y, z - 1]))) {
          const blk = this.buildingBlock(null)
          if (!blk) fail('missing_items', 'needs a block to step on')
          await this.placeAt([x, y, z - 1], blk)
        }
        await this.stepTo([x, y + 1, z - 1])
        this.progress++
      }
    } finally {
      this.mv.canDig = prevDig
    }
  }

  buildingBlock (want) {
    if (want) return itemIds(want).find(i => this.count1(i) > 0) ?? null
    for (const n of ['cobblestone', 'dirt', 'cobbled_deepslate', 'netherrack', 'stone', 'andesite', 'diorite', 'granite', 'oak_planks', 'sand']) if (this.count1(n) > 0) return n
    return null
  }

  async vPillar (a) {
    const n = Math.max(nArg(a, 'n', 1), 1)
    for (let i = 0; i < n; i++) {
      const blk = this.buildingBlock(a.block)
      if (!blk) fail('missing_items', 'no blocks to pillar with')
      const [x, y, z] = this.me()
      if (!D.passable(this.blockName([x, y + 2, z]))) fail('unreachable', 'ceiling above')
      await this.hold(blk)
      const ref = this.bot.blockAt(new Vec3(x, y - 1, z))
      await this.bot.lookAt(new Vec3(x + 0.5, y, z + 0.5), true)
      this.bot.setControlState('jump', true)
      const t = Date.now()
      while (this.bot.entity.position.y < y + 1.05 && Date.now() - t < 1000) await sleep(20)
      try { await this.bot.placeBlock(ref, new Vec3(0, 1, 0)) } catch (e) { this.log({ pillar: String(e) }) }
      this.bot.setControlState('jump', false)
      await sleep(350)
      if (this.blockName([x, y, z]) === 'air' || this.me()[1] <= y) fail('server_refused', 'could not pillar up')
      this.progress++
      this.check()
    }
  }

  async vBridge (a) {
    const [dx, dz] = this.dirOf(a)
    const n = Math.max(nArg(a, 'n', 1), 1)
    for (let i = 0; i < n; i++) {
      const [x, y, z] = this.me()
      const [nx, nz] = [x + dx, z + dz]
      if (!D.passable(this.blockName([nx, y, nz])) || !D.passable(this.blockName([nx, y + 1, nz]))) fail('unreachable', 'blocked')
      if (!D.solid(this.blockName([nx, y - 1, nz]))) {
        const blk = this.buildingBlock(a.block)
        if (!blk) fail('missing_items', 'no blocks to bridge with')
        await this.hold(blk)
        this.bot.setControlState('sneak', true)
        // creep to the edge, then place against the side of the block we stand on
        await this.bot.lookAt(new Vec3(x + 0.5 + dx * 0.5, y - 0.5, z + 0.5 + dz * 0.5), true)
        this.bot.setControlState('back', true)
        await sleep(150)
        this.bot.setControlState('back', false)
        const ref = this.bot.blockAt(new Vec3(x, y - 1, z))
        try { await this.bot.placeBlock(ref, new Vec3(dx, 0, dz)) } catch (e) { this.log({ bridge: String(e) }) }
        this.bot.setControlState('sneak', false)
        if (!D.solid(this.blockName([nx, y - 1, nz]))) fail('server_refused', 'could not place the bridge block')
      }
      await this.stepTo([nx, y, nz])
      this.progress++
    }
  }

  async vSwimUp () {
    this.bot.setControlState('jump', true)
    try {
      for (let k = 0; k < 64 && this.blockName([this.me()[0], this.me()[1] + 1, this.me()[2]]) === 'water'; k++) await this.spend(0.4)
    } finally { this.bot.setControlState('jump', false) }
  }

  async vFish (a) {
    if (this.count1('fishing_rod') === 0) fail('missing_tool', 'needs fishing_rod')
    const w = this.findBlocks(this.me(), ['water'], 6, 1)
    if (!w.length) fail('no_target_known', 'no water within 6')
    await this.hold('fishing_rod')
    await this.bot.lookAt(v3(w[0]).offset(0.5, 0.5, 0.5))
    for (let i = 0; i < Math.max(nArg(a, 'n', 1), 1); i++) {
      await this.guard(this.bot.fish())
      this.progress++
    }
  }

  // ------------------------------------------------------------------ crafting
  async station (names) {
    const me = this.me()
    const f = this.findBlocks(me, names, 24, 8)
    const cands = !this.sky() ? f.filter(p => Math.abs(p[1] - me[1]) <= 5) : f
    if (!cands.length) fail('missing_tool', `no reachable ${names[0]} nearby — craft and place ${names[0]} here`)
    for (const p of cands) {
      const allowDigFallback = this.sky() && Math.abs(p[1] - me[1]) <= 4
      try {
        await this.goto(p, 3.5, { allowDigFallback, digCapMs: 4000 })
        return p
      } catch (e) {
        if (e instanceof Halt && e.kind === 'fail' && e.cause === 'no_path') continue
        throw e
      }
    }
    fail('missing_tool', `no reachable ${names[0]} nearby — craft and place ${names[0]} here`)
  }

  async vCraft (a) {
    const outs = itemIds(a.item)
    if (!outs.length) fail('invalid', 'unknown item')
    const want = Math.max(nArg(a, 'n', 1), 1)
    const recipes = outs.flatMap(o => D.recipes.get(o) || [])
    if (!recipes.length) fail('invalid', `${valLabel(a.item)} cannot be crafted`)
    let made = 0
    let table = null
    // If asking to craft a crafting_table inside seq[...] when one is already placed within 6m
    // and we don't have spare planks (or already hold one), reuse the existing nearby table instead of failing the sequence.
    // Never bypass standalone `craft crafting_table` (which must fail missing_items instead of returning fake ok 0s).
    if (this._inSeq > 0 && outs.length === 1 && outs[0] === 'crafting_table' && want === 1 && this.nearbyStationPos('crafting_table', 6)) {
      const canCraft = recipes.some(r => r.in.every(([i, c]) => this.count1(i) >= c))
      if (!canCraft || this.count1('crafting_table') > 0) return
    }
    while (made < want) {
      const r = recipes.find(r => r.in.every(([i, c]) => this.count1(i) >= c))
      if (!r) {
        const missing = r => r.in.reduce((s, [i, c]) => s + Math.max(0, c - this.count1(i)), 0)
        // ties (stone_pickaxe: cobblestone / blackstone / cobbled_deepslate; table: any planks): name the variant
        // the bot can make (planks of a wood it holds), else the common one, like the simulator's data order
        // (the minecraft-data order gave "need 3 cobbled_deepslate", "need 4 cherry_planks", never seen in training)
        const r0 = recipes.reduce((p, q) => missing(q) < missing(p) || (missing(q) === missing(p) && this._rankRecipe(q) < this._rankRecipe(p)) ? q : p)
        const miss = r0.in.filter(([i, c]) => this.count1(i) < c).map(([i, c]) => `${c - Math.min(this.count1(i), c)} ${i}`)
        fail('missing_items', `need ${miss.join(', ')}`)
      }
      if (r.table && !table) table = this.bot.blockAt(v3(await this.station(['crafting_table'])))
      const id = this.bot.registry.itemsByName[r.out].id
      const before = this.count1(r.out)
      const mr = this.bot.recipesFor(id, null, 1, r.table ? table : null)
        .find(m => m.delta.every(d => d.count >= 0 || r.in.some(([i]) => this.bot.registry.items[d.id]?.name === i))) ??
        this.bot.recipesFor(id, null, 1, r.table ? table : null)[0]
      if (!mr) fail('server_refused', `no server recipe for ${r.out}`)
      await this.guard(this.bot.craft(mr, 1, r.table ? table : null))
      for (let k = 0; k < 30 && this.count1(r.out) === before; k++) await sleep(50)
      await sleep(100)
      const got = this.count1(r.out) - before
      if (got <= 0) fail('server_refused', `craft ${r.out} failed`)
      made += got
      this.progress++
    }
  }

  async vSmelt (verb, a) {
    const ins = itemIds(a.input)
    const inp = ins.find(i => this.count1(i) > 0) ?? ins[0]
    if (!inp) fail('invalid', 'unknown item')
    const sm = D.smelt.get(inp)
    if (!sm) fail('invalid', `${inp} cannot be smelted`)
    if ((verb === 'blast' && !sm.ore) || (verb === 'smoke' && !sm.food)) fail('invalid', `${verb} does not take ${inp}`)
    const have = this.count1(inp)
    if (!have) fail('missing_items', `need ${inp}`)
    let n = Math.max(Math.min(nArg(a, 'n', have), have), 1)
    const st = verb === 'blast' ? 'blast_furnace' : verb === 'smoke' ? 'smoker' : 'furnace'
    const pos = await this.station([st])
    const allOwnedFuels = this.invNames().filter(i => D.fuel.has(i) && i !== inp).sort((p, q) => D.fuel.get(q) - D.fuel.get(p))
    let fuels = a.fuel ? itemIds(a.fuel).filter(i => this.count1(i) > 0) : allOwnedFuels
    if (!fuels.length && a.fuel) fuels = allOwnedFuels
    let need = n
    const burn = []
    for (const f of fuels) {
      if (need <= 0) break
      const per = D.fuel.get(f) || 0
      if (per <= 0) continue
      const k = Math.min(Math.ceil(need / per), this.count1(f))
      if (k > 0) { burn.push([f, k]); need -= k * per }
    }
    if (need > 0 && !burn.length) fail('missing_items', 'need fuel (coal, charcoal, planks...)')
    if (need > 0) n = Math.max(Math.floor(n - need), 0)
    const furBlk = this.bot.blockAt(v3(pos))
    if (!furBlk) fail('no_target_known', `${st} vanished at (${pos.join(',')})`)
    const fur = await this.guard(this.bot.openFurnace(furBlk))
    try {
      const id = n => this.bot.registry.itemsByName[n].id
      for (const [f, k] of burn) await fur.putFuel(id(f), null, k)
      await fur.putInput(id(inp), null, n)
      let got = 0
      while (got < n) {
        await this.spend(0.5)
        const out = fur.outputItem()
        if (out && out.count > 0) { await fur.takeOutput(); got += out.count; this.progress += out.count }
        if (!fur.inputItem() && !fur.outputItem() && got < n) break
      }
    } finally {
      try {
        if (fur.inputItem()) await fur.takeInput()
        if (fur.fuelItem()) await fur.takeFuel()
        if (fur.outputItem()) await fur.takeOutput()
      } catch {}
      fur.close()
    }
    if (need > 0) fail('missing_items', 'ran out of fuel')
  }

  // ------------------------------------------------------------------ world
  // Place item `blk` at q against any solid neighbour.
  async placeAt (q, blk) {
    const faces = [[0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0]]
    const me = this.me()
    if (bdist(me, q) > 4.5) await this.goto(q, 4)
    await this.hold(blk)
    for (const [fx, fy, fz] of faces) {
      const r = [q[0] + fx, q[1] + fy, q[2] + fz]
      if (!D.solid(this.blockName(r))) continue
      const ref = this.bot.blockAt(v3(r))
      try { await this.bot.placeBlock(ref, new Vec3(-fx, -fy, -fz)); break } catch (e) {
        this.log({ place: String(e), q, r })
        await sleep(100)
        if (this.blockName(q) !== 'air' && !D.isLiquid(this.blockName(q))) break
      }
    }
    await sleep(100)
    const now = this.blockName(q)
    if (D.isAir(now) || D.isLiquid(now)) fail('server_refused', `could not place ${blk} at (${q.join(',')})`)
  }

  async placeOne (q, blk) {
    const bid = D.items.has(blk) && D.blocks.has(blk) ? blk : null
    if (!bid) fail('invalid', `${blk} cannot be placed`)
    const cur = this.blockName(q)
    if (cur === bid) return false
    if (!D.passable(cur) && !D.isLiquid(cur)) fail('invalid', `(${q.join(',')}) is occupied by ${cur}`)
    const support = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].some(([x, y, z]) => D.solid(this.blockName([q[0] + x, q[1] + y, q[2] + z])))
    if (!support) fail('invalid', 'nothing to place against')
    if (!this.count1(blk)) fail('missing_items', `need ${blk}`)
    const me = this.me()
    const inMe = pkey(q) === pkey(me) || pkey(q) === pkey([me[0], me[1] + 1, me[2]])
    if (inMe) {
      if (pkey(q) === pkey(me) && D.passable(this.blockName([me[0], me[1] + 2, me[2]]))) {
        await this.vPillar({ block: { name: blk } })
        this.progress--   // counted by the caller
        if (bid === 'chest' && !this.chests.some(c => pkey(c) === pkey(q))) { this.chests.push(q); this.chestInv.set(pkey(q), []) }
        return true
      }
      fail('invalid', 'would place inside the bot')
    }
    await this.placeAt(q, blk)
    this.placed.add(pkey(q))
    if (bid === 'chest' && !this.chests.some(c => pkey(c) === pkey(q))) { this.chests.push(q); this.chestInv.set(pkey(q), []) }
    return true
  }

  async vPlace (a) {
    const ids = itemIds(a.block)
    const blk = ids.find(i => this.count1(i) > 0) ?? ids[0]
    if (!blk) fail('invalid', 'unknown block')
    // If placing crafting_table inside seq[...] without explicit coordinates and one is already within 6m, reuse it cleanly
    if (this._inSeq > 0 && !a.at && blk === 'crafting_table' && this.count1(blk) === 0 && this.nearbyStationPos('crafting_table', 6)) {
      return
    }
    let ps
    if (a.at) ps = this.posset(a.at); else {
      const f = this.freeSpot()
      if (!f) fail('invalid', 'no free spot around')
      ps = [f]
    }
    for (const q of ps) if (await this.placeOne(q, blk)) this.progress++
  }

  freeSpot () {
    const [x, y, z] = this.me()
    for (const dy of [0, 1, -1]) {
      for (const [dx, dz] of [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1], [2, 0], [0, 2], [-2, 0], [0, -2]]) {
        const q = [x + dx, y + dy, z + dz]
        const cur = this.blockName(q)
        if (D.passable(cur) && !D.isLiquid(cur) && D.solid(this.blockName([q[0], q[1] - 1, q[2]]))) return q
      }
    }
    return null
  }

  async vBuild (a) {
    const name = asName(a.plan)
    if (!name) fail('invalid', 'build needs a plan')
    const bp = this.blueprints.get(name)
    if (!bp) fail('invalid', `unknown blueprint ${name}`)
    let at
    if (a.at?.pos) at = this.rel(a.at.pos)
    else if (a.at) at = this.targetPos(this.resolve(a.at)) ?? this.me()
    else { const p = this.me(); at = [p[0] + 2, p[1], p[2] + 2] }
    const facing = B.facingId(asName(a.facing) || 'north')
    this.builds.set(name, [at, facing])
    const missing = new Map()
    const explicitTimeout = num(a.timeout)
    const timeoutSec = explicitTimeout != null
      ? explicitTimeout
      : Math.min(300, Math.max(60, this.activeExpectWithin ?? 60))
    const buildDeadlineMs = Date.now() + timeoutSec * 1000
    let total = 0
    const planned = []
    let prev = null
    for (const [l, b] of bp.cells) {
      const q = B.toWorld(l, bp.size, at, facing)
      const upper = prev && prev[1] === b && pkey(prev[0]) === pkey([q[0], q[1] - 1, q[2]]) && b.endsWith('_door')
      prev = [q, b]
      if (upper) continue
      const isAirTarget = D.isAir(b)
      const it = !isAirTarget && D.items.has(b) ? b : null
      planned.push({ l, b, q, isAirTarget, it })
      if (it) total++
    }
    // Bottom-up layer sort: clear air before solid placements within each Y level so foundations/walls precede roofs (>4.5m)
    planned.sort((p, q) =>
      (p.q[1] - q.q[1]) ||
      ((p.isAirTarget ? 0 : 1) - (q.isAirTarget ? 0 : 1)) ||
      (p.q[2] - q.q[2]) ||
      (p.q[0] - q.q[0])
    )
    let placedOk = 0
    let blocked = 0
    const buildBreakdown = () => {
      const miss = [...missing].filter(([, n]) => n > 0).map(([i, n]) => `${n} ${i}`)
      const parts = [`placed ${placedOk}/${total}`]
      if (blocked > 0) parts.push(`blocked ${blocked}`)
      if (miss.length) parts.push(`missing ${miss.join(', ')}`)
      return { parts, miss }
    }
    for (const cell of planned) {
      this.check()
      const { b, q, isAirTarget, it } = cell
      if (Date.now() > buildDeadlineMs) {
        const { parts } = buildBreakdown()
        fail('timeout', `build ${name} exceeded ${timeoutSec}s (${parts.join(', ')})`)
      }
      const cur = this.blockName(q)
      if (isAirTarget) {
        if (!D.isAir(cur) && !D.isLiquid(cur)) {
          try { await this.mineAt(q, null) } catch (e) {
            if (e instanceof Halt && e.kind === 'fail') { blocked++; continue }
            throw e
          }
        }
        continue
      }
      if (!it) continue
      if (cur === b) { placedOk++; continue }
      if (!D.passable(cur)) {
        if (!D.isAir(cur) && !D.isLiquid(cur)) {
          try { await this.mineAt(q, null) } catch (e) {
            if (e instanceof Halt && e.kind === 'fail') { blocked++; continue }
            throw e
          }
        }
      }
      if (!this.count1(it)) { missing.set(it, (missing.get(it) || 0) + 1); continue }
      const me = this.me()
      // High roof reachability (>4.5m): try stepping onto a nearby elevated placed/solid ledge first
      if (q[1] - me[1] > 4) {
        try { await this.goto([q[0], q[1] - 2, q[2]], 3.5, { allowDigFallback: false }) } catch (e) {
          if (!(e instanceof Halt && e.kind === 'fail')) throw e
        }
      }
      const me2 = this.me()
      if (pkey(q) === pkey(me2) || pkey(q) === pkey([me2[0], me2[1] + 1, me2[2]])) {
        try { await this.gotoXZ(q[0] + 2, q[2] + 2, 1) } catch (e) { if (!(e instanceof Halt && e.kind === 'fail')) throw e }
      }
      try { await this.placeAt(q, it) } catch (e) {
        if (e instanceof Halt && e.kind === 'fail') { blocked++; continue }
        throw e
      }
      this.placed.add(pkey(q))
      if (b === 'chest' && !this.chests.some(c => pkey(c) === pkey(q))) { this.chests.push(q); this.chestInv.set(pkey(q), []) }
      this.progress++
      placedOk++
    }
    const { parts, miss } = buildBreakdown()
    if (miss.length || blocked > 0 || placedOk < total) {
      fail(miss.length ? 'missing_items' : 'unreachable', parts.join(', '))
    }
  }

  async equipBestArmor () {
    const inNether = this.dimension() === 'the_nether'
    const wornNow = this.worn()
    let reservedGoldSlot = -1
    if (inNether) {
      // Reserve one slot for golden armor so Piglins remain neutral (prefer boots > helmet > legs > chestplate)
      const prefOrder = [3, 0, 2, 1]
      const goldPieces = []
      for (const s of prefOrder) {
        if (wornNow[s] && wornNow[s].startsWith('golden_')) { reservedGoldSlot = s; break }
      }
      if (reservedGoldSlot < 0) {
        for (const s of prefOrder) {
          const gName = this.invNames().find(i => i.startsWith('golden_') && D.armor.get(i)?.[0] === s)
          if (gName) {
            reservedGoldSlot = s
            goldPieces.push([s, gName])
            break
          }
        }
        for (const [s, gName] of goldPieces) {
          const it = this.invItems().find(x => x.name === gName)
          if (it) { try { await this.bot.equip(it, D.ARMOR_SLOTS[s]) } catch {} }
        }
      }
    }
    for (let slot = 0; slot < 4; slot++) {
      if (inNether && slot === reservedGoldSlot) continue
      const curName = this.worn()[slot]
      const cur = curName ? (D.armor.get(curName)?.[1] ?? 0) : 0
      let best = null
      for (const i of this.invNames()) {
        const ar = D.armor.get(i)
        if (ar && ar[0] === slot && (!best || ar[1] > best[0])) best = [ar[1], i]
      }
      if (best && best[0] > cur) {
        try { await this.bot.equip(this.invItems().find(x => x.name === best[1]), D.ARMOR_SLOTS[slot]) } catch {}
      }
    }
  }

  // ------------------------------------------------------------------ combat / survival
  async vFight (a, once) {
    if (!a.target) fail('invalid', 'fight needs a target')
    const t = this.resolve(a.target)
    if (t.mob == null) fail('invalid', 'not a creature')
    await this.equipBestArmor()
    const w = D.bestWeapon(this.invNames())
    if (w) await this.hold(w)
    const [, rate0] = D.weapon.get(this.heldName()) ?? [1, 4]
    const rate = Math.max(Math.min(rate0, 1.6), 0.6)
    let swings = 0
    for (;;) {
      const e = this.bot.entities[t.mob]
      if (!e || !e.isValid) { this.progress++; await this.pickupNear(3); return }
      if (e.type === 'player') fail('invalid', 'will not hit a player')
      const isBoss = BOSSES.has(e.name)
      const retreatHp = isBoss ? 3 : 7
      if (D.hostile.has(e.name) && this.bot.health <= retreatHp) {
        throw new Halt('interrupted', 'danger', 'low_hp_retreat')
      }
      const mp = arr(e.position)
      const reachLim = e.name === 'ender_dragon' ? 5.5 : 3.1
      if (e.position.distanceTo(this.bot.entity.position) > reachLim) { await this.goto(mp, isBoss ? 3.5 : 2.2); continue }
      // Enderman safe-aim: aim at feet (0.35m) to avoid eye-contact teleport/aggro loop
      const aimY = e.name === 'enderman' ? 0.35 : (e.height ?? 1.6) * 0.8
      await this.bot.lookAt(e.position.offset(0, aimY, 0), true)
      this.bot.attack(e)
      swings++
      if (once) { await this.spend(0.3); return }
      await this.spend(1 / rate)
      if (swings > 200) fail('timeout')
    }
  }

  async vEat (a) {
    if (this.bot.food >= 20) fail('invalid', 'not hungry')
    const cands = a.food ? itemIds(a.food) : this.invNames().filter(i => D.food.has(i))
    const gap = 20 - this.bot.food
    const score = i => {
      const [p, s] = D.food.get(i)
      const bad = ['rotten_flesh', 'spider_eye', 'poisonous_potato', 'pufferfish'].includes(i)
      return Math.min(p, gap) + s * 0.3 - (bad ? 20 : 0) - Math.max(p - gap, 0) * 0.2
    }
    const ok = cands.filter(i => this.count1(i) > 0 && D.food.has(i))
    if (!ok.length) fail('missing_items', 'no food')
    const f = ok.reduce((p, q) => score(q) > score(p) ? q : p)
    await this.hold(f)
    const n0 = this.count1(f)
    await this.guard(this.bot.consume())
    for (let k = 0; k < 20 && this.count1(f) === n0; k++) await sleep(50)
    this.progress++
  }

  async vSleep (a, spawnOnly) {
    let bed
    if (a.at) { bed = this.targetPos(this.resolve(a.at)); if (!bed) fail('no_target_known') } else {
      const beds = D.blocksOf('beds', true)
      const f = this.findBlocks(this.me(), beds, 32, 1)
      if (!f.length) fail('no_target_known', 'no bed within 32')
      bed = f[0]
    }
    if (!spawnOnly && !this.isNight()) fail('invalid', 'can only sleep at night')
    await this.goto(bed, 2)
    const blk = this.bot.blockAt(v3(bed))
    if (spawnOnly) { await this.bot.activateBlock(blk); await this.spend(0.3); return }
    if (this.hostileDist() < 8) fail('danger', 'monsters nearby')
    try { await this.bot.sleep(blk) } catch (e) { fail('server_refused', String(e.message || e).slice(0, 80)) }
    const t = Date.now()
    while (this.bot.isSleeping && Date.now() - t < 15000) await this.spend(0.25)
    // the time update can arrive just after the wake-up
    for (let k = 0; k < 8 && this.isNight(); k++) await this.spend(0.25)
    if (!this.isNight()) this.events.push('slept until morning')
  }

  async equipBest () {
    await this.equipBestArmor()
    const w = D.bestWeapon(this.invNames())
    if (w) await this.hold(w)
  }

  async vEnterPortal (a) {
    const startDim = this.dimension()
    let portalPos = null
    if (a?.target) {
      portalPos = this.targetPos(this.resolve(a.target))
    } else {
      const found = this.findBlocks(this.me(), ['nether_portal', 'end_portal'], 32, 1)
      if (found.length) portalPos = found[0]
    }
    if (!portalPos) fail('no_target_known', 'no nether_portal or end_portal within 32m')
    const pName = this.blockName(portalPos)
    await this.goto(portalPos, 0, { exact: true })
    const waitEnd = Date.now() + 10000
    while (Date.now() < waitEnd && this.dimension() === startDim) {
      await this.spend(0.25)
    }
    const newDim = this.dimension()
    if (newDim === startDim) fail('timeout', `still in ${startDim} after entering ${pName}`)
    try { await this.bot.waitForChunksToLoad() } catch {}
    await this.spend(0.4)
    const destPos = this.me()
    if ((startDim === 'overworld' && newDim === 'the_nether') || (startDim === 'the_nether' && newDim === 'overworld')) {
      const owPos = startDim === 'overworld' ? portalPos : destPos
      const nhPos = startDim === 'the_nether' ? portalPos : destPos
      this.portals = this.portals.filter(pr => bdist(pr.ow, owPos) > 16)
      this.portals.push({ ow: owPos, nh: nhPos })
      if (this.portals.length > 8) this.portals = this.portals.slice(-8)
    }
    this.events.push(`entered_portal ${startDim}->${newDim} at (${destPos.join(',')})`)
    this.progress++
    try { this.onStateChange() } catch {}
  }

  async vBarter (a) {
    const n = Math.max(1, nArg(a, 'n', 1))
    const have = this.count1('gold_ingot')
    if (have <= 0) fail('missing_items', 'need gold_ingot to barter with piglin')
    const toSpend = Math.min(n, have)
    let piglin = null
    if (a?.target) {
      const t = this.resolve(a.target)
      if (t.mob != null) piglin = this.bot.entities[t.mob]
    }
    if (!piglin) {
      const me = this.bot.entity.position
      piglin = this.living()
        .filter(e => e.name === 'piglin' && !isBaby(this.bot, e) && e.position.distanceTo(me) <= 24)
        .sort((p, q) => p.position.distanceTo(me) - q.position.distanceTo(me))[0]
    }
    if (!piglin) fail('no_target_known', 'no adult piglin within 24m')
    await this.equipBestArmor()
    for (let k = 0; k < toSpend; k++) {
      if (!this.bot.entities[piglin.id]) fail('no_target_known', 'piglin disappeared')
      await this.approach({ mob: piglin.id }, 3.5)
      await this.bot.lookAt(piglin.position.offset(0, 1.1, 0), true)
      const st = this.invItems().find(x => x.name === 'gold_ingot')
      if (!st) break
      await this.bot.toss(st.type, null, 1)
      await this.spend(6.5)
      await this.pickupNear(6, { waitMs: 400 })
      this.progress++
    }
  }

  async vRecoverDeath (a) {
    const targetPos = this.lastDeath?.pos || this.placePos('last_death')
    if (!targetPos) fail('no_target_known', 'no @last_death location recorded')
    if (this.lastDeath?.dim && this.lastDeath.dim !== this.dimension()) {
      fail('unreachable', `death was in ${this.lastDeath.dim}, currently in ${this.dimension()}`)
    }
    await this.goto(targetPos, 2)
    await this.pickupNear(8, { waitMs: 500 })
    await this.equipBestArmor()
    this.progress++
  }

  async vEquip (a) {
    const ids = itemIds(a.item)
    const it = ids.find(i => this.count1(i) > 0)
    if (!it) fail('missing_items', `no ${valLabel(a.item)}`)
    const ar = D.armor.get(it)
    if (ar) await this.bot.equip(this.invItems().find(x => x.name === it), D.ARMOR_SLOTS[ar[0]]); else await this.hold(it)
    return this.spend(0.3)
  }

  async tossItems (ids, n) {
    let left = n
    for (const i of ids) {
      while (left > 0) {
        const st = this.invItems().find(x => x.name === i)
        if (!st) break
        const k = Math.min(st.count, left)
        await this.bot.toss(st.type, null, k)
        left -= k
      }
    }
  }

  async vDrop (a) {
    const ids = itemIds(a.item)
    const have = this.count(ids)
    if (!have) fail('missing_items', `no ${valLabel(a.item)}`)
    await this.tossItems(ids, Math.min(nArg(a, 'n', have), have))
    return this.spend(0.3)
  }

  async vToss (a) {
    const keep = new Set([...this.keep, ...itemIds(a.keep)])
    const junk = JUNK.filter(n => !keep.has(n))
    const n = this.count(junk)
    if (!n) return
    await this.tossItems(junk, n)
    this.progress++
    return this.spend(1)
  }

  addChest (p) { if (!this.chests.some(c => pkey(c) === pkey(p))) { this.chests.push(p); if (!this.chestInv.has(pkey(p))) this.chestInv.set(pkey(p), []) } }

  chestTarget (v, needing) {
    if (v) {
      const p = this.targetPos(this.resolve(v))
      if (!p) fail('no_target_known')
      if (!/chest|barrel/.test(this.blockName(p))) {
        const c = this.chests.slice().sort((a, b) => bdist(a, p) - bdist(b, p))[0]
        if (!c || bdist(c, p) >= 8) fail('no_target_known', 'no chest there')
        return c
      }
      this.addChest(p)
      return p
    }
    const me = this.me()
    let known = this.chests.slice()
    if (needing) known = known.filter(c => (this.chestInv.get(pkey(c)) || []).some(([i]) => needing.includes(i)))
    known.sort((a, b) => bdist(a, me) - bdist(b, me))
    if (known.length) return known[0]
    if (needing) fail('no_target_known', 'no known chest has it')
    const f = this.findBlocks(me, ['chest'], 24, 1)
    if (!f.length) fail('no_target_known', 'no chest known')
    this.addChest(f[0])
    return f[0]
  }

  async openChest (c) {
    await this.goto(c, 3.5)
    const blk = this.bot.blockAt(v3(c))
    if (!blk) fail('no_target_known', `chest not loaded at (${c.join(',')})`)
    let timer = null
    const timeoutP = new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Halt('fail', 'server_refused', `openChest timed out after 3500ms at (${c.join(',')})`)), 3500)
    })
    try {
      const w = await this.guard(Promise.race([this.bot.openContainer(blk), timeoutP]))
      return w
    } finally {
      if (timer) clearTimeout(timer)
    }
  }

  rememberChest (c, w) {
    this.chestInv.set(pkey(c), w.containerItems().map(i => [i.name, i.count]))
  }

  async vStore (a) {
    const c = this.chestTarget(a.chest, null)
    const filter = itemIds(a.filter)
    const keep = new Set([...this.keep, ...itemIds(a.keep)])
    const held = this.heldName()
    const w = await this.openChest(c)
    let moved = 0
    try {
      for (const it of w.items()) {
        const n = it.name
        const prot = keep.has(n) || (n === held && !filter.length) ||
          (!filter.length && (D.weapon.has(n) || D.armor.has(n) || D.food.has(n) || n === 'torch' || /_(pickaxe|axe|shovel)$/.test(n)))
        if (prot || (filter.length && !filter.includes(n))) continue
        try { await w.deposit(it.type, null, it.count); moved += it.count } catch (e) { this.log({ store: String(e) }); break }
      }
      this.rememberChest(c, w)
    } finally { w.close() }
    await this.spend(0.2)
    if (!moved) fail('invalid', 'nothing to store (or chest full)')
    this.progress++
  }

  async vTake (a) {
    const ids = itemIds(a.item)
    const c = this.chestTarget(a.chest, ids)
    const n = nArg(a, 'n', 64)
    const w = await this.openChest(c)
    let got = 0
    try {
      for (const it of w.containerItems()) {
        if (!ids.includes(it.name) || got >= n) continue
        const k = Math.min(it.count, n - got)
        try { await w.withdraw(it.type, null, k); got += k } catch (e) { this.log({ take: String(e) }); break }
      }
      this.rememberChest(c, w)
    } finally { w.close() }
    await this.spend(0.2)
    if (!got) fail('missing_items', `chest has no ${valLabel(a.item)}`)
    this.progress++
  }

  async vGive (a) {
    if (!a.to) fail('invalid', 'give needs a player')
    const t = this.resolve(a.to)
    const ids = itemIds(a.item)
    const have = this.count(ids)
    if (!have) fail('missing_items', `no ${valLabel(a.item)}`)
    await this.approach(t, 2.5)
    const e = this.bot.entities[t.mob]
    if (e) await this.bot.lookAt(e.position.offset(0, 1.2, 0), true)
    const n = Math.min(nArg(a, 'n', 1), have)
    await this.tossItems(ids, n)
    this.events.push(`gave ${n} ${valLabel(a.item)}`)
    this.progress++
    return this.spend(0.5)
  }

  // ================================================================== queries
  query (s) {
    const a = s.args || {}
    switch (s.verb) {
      case 'recipe': {
        const lines = []
        for (const o of itemIds(a.item)) {
          const ranked = (D.recipes.get(o) || []).slice().sort((p, q) => this._rankRecipe(p) - this._rankRecipe(q))
          for (const r of ranked.slice(0, 2)) lines.push(`${o} x${r.n} <- ${r.in.map(([i, c]) => `${c} ${i}`).join(' + ')}${r.table ? ' (crafting_table)' : ''}`)
          const src = [...D.smelt].find(([, v]) => v.out === o)
          if (src) lines.push(`${o} <- smelt ${src[0]}`)
        }
        return lines.length ? lines.join(' ; ') : 'no recipe'
      }
      case 'find': {
        const ids = itemIds(a.item)
        const mode = asName(a.in) || 'any'
        const out = []
        if (mode !== 'world') {
          this.chests.forEach((c, k) => {
            const n = (this.chestInv.get(pkey(c)) || []).filter(([i]) => ids.includes(i)).reduce((s, x) => s + x[1], 0)
            if (n > 0) out.push(`$c${k} ${n} (${c.join(',')})`)
          })
        }
        if (mode !== 'chests') {
          const blocks = ids.filter(i => D.blocks.has(i))
          for (const b of D.blocks.values()) if (D.isOre(b.name) && b.drops.some(d => ids.includes(d[0]))) blocks.push(b.name)
          const me = this.me()
          for (const p of this.findBlocks(me, blocks, 32, nArg(a, 'n', 3))) out.push(`${this.blockName(p)} ${Math.round(bdist(me, p))}m (${p.join(',')})`)
        }
        return out.length ? out.join(' ; ') : 'nothing known'
      }
      case 'scan': { const [b, e] = this.scanRefs(nArg(a, 'radius', 16), 12); return [...b, ...e].join(' ; ') }
      case 'path_cost': {
        try {
          const p = this.targetPos(this.resolve(a.target))
          if (!p) return 'no_target_known'
          const r = this.bot.pathfinder.getPathTo(this.mv, new goals.GoalNear(p[0], p[1], p[2], 1.5), 2000)
          if (r.status !== 'success') return 'no_path'
          const digs = r.path.reduce((s, m) => s + (m.toBreak?.length || 0), 0)
          return `${Math.round(bdist(this.me(), p))}m ${Math.round(r.path.length * 0.23 + digs * 0.8)}s${digs ? ` dig ${digs}` : ''}`
        } catch (e) { return e instanceof Halt ? (e.cause || 'no_target_known') : 'no_path' }
      }
      case 'materials': {
        const name = asName(a.plan) || ''
        const bp = this.blueprints.get(name)
        if (!bp) return `unknown blueprint ${name}`
        const need = new Map()
        let prev = null
        for (const [l, b] of bp.cells) {
          const upper = prev && prev[1] === b && pkey(prev[0]) === pkey([l[0], l[1] - 1, l[2]]) && b.endsWith('_door')
          prev = [l, b]
          if (upper || D.isAir(b) || !D.items.has(b)) continue
          need.set(b, (need.get(b) || 0) + 1)
        }
        return [...need].sort((p, q) => q[1] - p[1]).map(([i, n]) => `${i} ${Math.min(this.count1(i), n)}/${n}`).join(', ')
      }
      case 'recall': {
        const q = (a.query?.text ?? asName(a.query) ?? '').toLowerCase()
        const lim = nArg(a, 'n', 5)
        const hits = [...this.notes].reverse()
          .filter(([k, v]) => !q || (k || '').toLowerCase().includes(q) || (v || '').toLowerCase().includes(q))
          .slice(0, lim)
          .map(([k, v]) => k ? `${k}: ${v}` : v)
        return hits.length ? hits.join(' ; ') : 'nothing found'
      }
    }
    return `unknown query ${s.verb}`
  }

  // ================================================================== meta
  meta (s) {
    if (s.op === 'blueprint') {
      const bp = B.compile(s.size, s.body)
      this.blueprints.set(s.name, bp)
      return `blueprint ${s.name} ${bp.cells.length} cells`
    }
    if (s.op !== 'call') throw new Error('invalid meta')
    const a = s.args || {}
    const name = k => asName(a[k])
    const text = k => a[k]?.text ?? asName(a[k])
    switch (s.verb) {
      case 'mark': {
        const n = name('name'); if (!n) throw new Error('mark needs a name')
        let p = this.me()
        if (a.at) {
          try { p = this.targetPos(this.resolve(a.at)) } catch { throw new Error('unknown target') }
          if (!p) throw new Error('unknown target')
        }
        this.places = this.places.filter(x => x[0] !== n)
        this.places.push([n, p])
        return `@${n} = (${p.join(',')})`
      }
      case 'forget': {
        const k = name('key'); if (!k) throw new Error('forget needs a name')
        this.places = this.places.filter(x => x[0] !== k)
        this.routines.delete(k); this.blueprints.delete(k)
        this.notes = this.notes.filter(n => n[0] !== k)
        return ''
      }
      case 'note': this.notes.push([name('key'), text('text') || '']); return ''
      case 'keep': this.keep = itemIds(a.items); return ''
      case 'save_routine': {
        if (!a.body) throw new Error('bad routine body')
        this.routines.set(name('name'), a.body)
        return ''
      }
      case 'project': {
        const cmd = name('cmd') || ''
        const n = name('name') || ''
        const idx = this.projects.findIndex(p => p.name === n)
        if (cmd === 'new') { this.projects.push({ name: n, goal: text('goal') || '', milestones: [], done: false }); this.focus = this.projects.length - 1 } else if (cmd === 'focus') {
          if (idx < 0) throw new Error('unknown project'); this.focus = idx
        } else if (cmd === 'done' || cmd === 'drop') {
          if (idx < 0) throw new Error('unknown project')
          this.projects[idx].done = true
          if (this.focus === idx) { const f = this.projects.findIndex(p => !p.done); this.focus = f < 0 ? null : f }
        } else throw new Error('unknown project command')
        return ''
      }
      case 'milestone': {
        const cmd = name('cmd') || ''
        const n = name('name') || ''
        if (cmd === 'add') {
          let pi = this.focus
          if (a.project) { pi = this.projects.findIndex(p => p.name === name('project')); if (pi < 0) throw new Error('unknown project') }
          if (pi == null) throw new Error('no project in focus')
          this.projects[pi].milestones.push({ name: n, text: text('text') || '', doneWhen: a.done_when || null, done: false })
        } else if (cmd === 'done') {
          for (const p of this.projects) for (const m of p.milestones) if (m.name === n) m.done = true
        } else throw new Error('unknown milestone command')
        return ''
      }
      case 'task': {
        const cmd = name('cmd')
        if (cmd === 'add') this.tasks.push([text('text') || '', false])
        else if (cmd === 'done') { const i = num(a.n ?? a.i) ?? 0; if (this.tasks[i]) this.tasks[i][1] = true }
        return ''
      }
    }
    throw new Error(`unknown meta ${s.verb}`)
  }

  checkMilestones () {
    for (const p of this.projects) {
      for (const m of p.milestones) {
        if (!m.done && m.doneWhen && this.eval(m.doneWhen, [], { k: 0 })) { m.done = true; this.events.push(`milestone ${m.name} done`) }
      }
    }
  }

  // ================================================================== conditions
  collectRel (c, out) {
    if (c.or || c.and) return (c.or || c.and).forEach(x => this.collectRel(x, out))
    if (c.not) return this.collectRel(c.not, out)
    if (c.metric && c.rel) out.push(this.metric(c.metric, c.arg))
  }

  eval (c, base, st) {
    if (c.or) { let r = false; for (const x of c.or) r = this.eval(x, base, st) || r; return r }
    if (c.and) { let r = true; for (const x of c.and) r = this.eval(x, base, st) && r; return r }
    if (c.not) return !this.eval(c.not, base, st)
    if (c.flag) return this.flag(c.flag)
    const v = this.metric(c.metric, c.arg)
    const t = c.rel ? (base[st.k++] ?? 0) + c.value : c.value
    switch (c.cmp) {
      case '<': return v < t
      case '<=': return v <= t
      case '>': return v > t
      case '>=': return v >= t
      case '==': return v === t
      case '!=': return v !== t
    }
    return false
  }

  flag (f) {
    const p = this.me()
    switch (f) {
      case 'night': return this.isNight()
      case 'day': return !this.isNight()
      case 'rain': return this.bot.isRaining
      case 'thunder': return (this.bot.thunderState ?? 0) > 0
      case 'inv_full': return this.freeSlots() === 0
      case 'idle': return this.idle
      case 'in_water': return this.blockName(p) === 'water'
      case 'in_lava': return this.blockName(p) === 'lava'
      case 'on_fire': return !!((this.bot.entity.metadata?.[0] ?? 0) & 1)
      case 'sky': return this.sky()
      case 'ok': return this.lastOk
    }
    return false
  }

  metric (m, arg) {
    switch (m) {
      case 'hp': return Math.ceil(this.bot.health)
      case 'food': return this.bot.food
      case 'sat': return this.bot.foodSaturation
      case 'xp': return this.bot.experience?.points ?? 0
      case 'armor': return this.armorPoints()
      case 'air': return this.safeAir()
      case 'y': return this.me()[1]
      case 'light': return this.light()
      case 'time': return (this.tod() / 1000 + 6) % 24
      case 'free_slots': return this.freeSlots()
      case 'hostile': return this.hostileDist()
      case 'chests': return this.chests.length
      case 'have': case 'stored': {
        const ids = arg?.name ? D.itemsOf(arg.name, false) : arg?.tag ? D.itemsOf(arg.tag, true) : []
        if (m === 'have') return this.count(ids)
        let s = 0
        for (const c of this.chests) for (const [i, n] of this.chestInv.get(pkey(c)) || []) if (ids.includes(i)) s += n
        return s
      }
      case 'dist': {
        try { const p = this.targetPos(this.resolve(arg)); return p ? bdist(p, this.me()) : 999 } catch { return 999 }
      }
      case 'near': {
        const kind = arg?.name ?? arg?.entity
        if (!kind) return 0
        const me = this.bot.entity.position
        return this.living().filter(e => e.type !== 'player' && (e.name === kind || (kind === 'hostile' && D.hostile.has(e.name))) && e.position.distanceTo(me) <= 16).length
      }
      case 'built': return arg?.name ? this.builtPct(arg.name) : 0
    }
    return 0
  }

  builtPct (name) {
    const bp = this.blueprints.get(name), b = this.builds.get(name)
    if (!bp || !b) return 0
    if (!bp.cells.length) return 100
    let ok = 0
    for (const [l, blk] of bp.cells) {
      const cur = this.blockName(B.toWorld(l, bp.size, b[0], b[1]))
      if (cur === blk || (D.isAir(cur) && D.isAir(blk))) ok++
    }
    return Math.floor(ok * 100 / bp.cells.length)
  }

  // ================================================================== <obs> and <d>
  distDir (p) {
    const me = this.me()
    const [dx, dy, dz] = [p[0] - me[0], p[1] - me[1], p[2] - me[2]]
    const dist = Math.round(Math.hypot(dx, dy, dz))
    let ang = Math.atan2(dx, -dz) * 180 / Math.PI
    if (ang < 0) ang += 360
    const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
    let dir = Math.abs(dx) < 0.6 && Math.abs(dz) < 0.6 ? '' : dirs[Math.floor((ang + 22.5) / 45) % 8]
    if (dy < -3) dir = dir ? `below-${dir}` : 'below'
    else if (dy > 3) dir = dir ? `above-${dir}` : 'above'
    return dir ? `${dist}m ${dir}` : `${dist}m`
  }

  entText (e) {
    const p = [e.position.x, e.position.y, e.position.z]
    if (e.name === 'item') {
      const it = (() => { try { return e.getDroppedItem() } catch { return null } })()
      return `item ${it?.name ?? '?'} x${it?.count ?? 1} ${this.distDir(p)}`
    }
    if (e.type === 'player') return `player ${e.username} ${this.distDir(p)}`
    let s = `${e.name} ${this.distDir(p)}`
    if (D.mc.farm.feed[e.name] || e.name === 'villager') s += isBaby(this.bot, e) ? ' baby' : ' adult'
    if (e.name === 'sheep') s += isShorn(this.bot, e) ? ' shorn' : ' woolly'
    if (e.name === 'wolf') s += isTamed(this.bot, e) ? ' tamed' : ' wild'
    if (e.vehicle?.id === this.bot.entity.id) s += ' leashed'
    const hp = entityState(this.bot, e, 'health')
    const max = D.mobInfo.get(e.name)?.hp
    if (hp != null && (D.hostile.has(e.name) || (max && hp < max))) s += ` hp ${Math.ceil(hp)}`
    return s
  }

  scanRefs (r, maxBlocks) {
    const me = this.me()
    const found = this.findBlocks(me, INTERESTING, r, 600)
    const used = new Set()
    const perKind = new Map()
    const groups = []
    for (const p of found) {
      if (used.has(pkey(p))) continue
      const b = this.blockName(p)
      const it = interest(b)
      if (!it) continue
      const [score, kind] = it
      const stack = [p], members = []
      used.add(pkey(p))
      while (stack.length) {
        const q = stack.pop()
        members.push(q)
        if (kind === 'crop' || members.length > 64) break
        for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
          const n = [q[0] + dx, q[1] + dy, q[2] + dz]
          if (used.has(pkey(n)) || this.blockName(n) !== b) continue
          if (kind === 'tree' && dy === 0) continue
          used.add(pkey(n)); stack.push(n)
        }
      }
      const k = (perKind.get(b) || 0) + 1
      perKind.set(b, k)
      if (k > (['liquid', 'resource'].includes(kind) ? 1 : 3)) continue
      const rep = kind === 'tree' ? members.reduce((x, y) => y[1] < x[1] ? y : x) : members.reduce((x, y) => bdist(y, me) < bdist(x, me) ? y : x)
      if (b === 'chest') this.addChest(rep)
      // Prioritize reachable same-level blocks (|dy|<=6) over buried/cliff blocks in <obs>
      const dyPenalty = Math.abs(rep[1] - me[1]) > 6 ? 35 : 0
      groups.push([score - dyPenalty, bdist(rep, me), rep, b, kind === 'liquid' ? 1 : members.length, kind])
    }
    groups.sort((x, y) => y[0] - x[0] || x[1] - y[1])
    groups.length = Math.min(groups.length, maxBlocks)
    this.obsBlocks = groups.map(g => [g[2], g[3]])
    const rows = groups.map(([, , p, b, n, kind], i) => {
      const extra = kind === 'crop' ? ` age ${this.bot.blockAt(v3(p))?.getProperties().age ?? 0}/${CROPS.get(b)}`
        : kind === 'tree' ? ' tree' : n > 1 ? ` x${n}` : ''
      return `$b${i} ${b} ${this.distDir(p)} (${p.join(',')})${extra}`
    })
    const mp = this.bot.entity.position
    const crystals = Object.values(this.bot.entities)
      .filter(e => e && (e.name === 'end_crystal' || e.name === 'ender_crystal') && e.position)
      .map(e => [e.position.distanceTo(mp), e]).filter(x => x[0] <= 75)
    const ents = [
      ...this.living()
        .filter(e => e.type === 'player' || !D.hostile.has(e.name) || Math.abs(e.position.y - mp.y) <= 5.5 || OVERHEAD_HOSTILES.has(e.name))
        .map(e => [e.position.distanceTo(mp), e]).filter(x => x[0] <= (OVERHEAD_HOSTILES.has(x[1].name) ? 64 : 32)),
      ...crystals,
      ...this.drops().map(e => [e.position.distanceTo(mp), e]).filter(x => x[0] <= 16)
    ].sort((x, y) => x[0] - y[0]).slice(0, 12)
    this.obsEnts = ents.map(x => x[1].id)
    const erows = ents.map(([, e], i) => `$e${i} ${this.entText(e)}`)
    return [rows, erows]
  }

  obs () {
    const bot = this.bot
    const [x, y, z] = this.me()
    const day = Math.floor(bot.time.time / DAY) + 1
    const tod = this.tod()
    const hh = String((Math.floor(tod / 1000) + 6) % 24).padStart(2, '0')
    const mm = String(Math.floor((tod % 1000) * 60 / 1000)).padStart(2, '0')
    const bb = bot.blockAt(bot.entity.position)?.biome
    const biome = bb?.name || bot.registry.biomes[bb?.id]?.name || '?'
    const out = ['<obs>']
    out.push(`t ${day}d ${hh}:${mm} ${this.isNight() ? 'night' : 'day'}${bot.isRaining ? ' rain' : ''} ; pos (${x},${y},${z}) ${biome} ${this.sky() ? 'sky' : 'no-sky'} ; light ${this.light()} ; dim ${this.dimension()}`)
    const airVal = this.safeAir()
    const air = airVal >= 20 ? 'ok' : `${airVal}/20`
    const burning = (bot.entity.metadata?.[0] ?? 0) & 1 ? ' burning' : ''
    out.push(`body hp ${Math.ceil(bot.health)}/20 food ${bot.food}/20 sat ${Math.floor(bot.foodSaturation)} armor ${this.armorPoints()} air ${air}${burning} ; held ${this.heldName() ?? '-'} ; worn ${this.worn().map(w => w ?? '-').join('/')}`)
    const inv = []
    for (const i of this.invItems()) { const e = inv.find(x => x[0] === i.name); if (e) e[1] += i.count; else inv.push([i.name, i.count]) }
    out.push(`inv ${inv.length ? inv.map(([n, k]) => `${n} ${k}`).join(', ') : '-'} ; free ${this.freeSlots()}/36`)
    const [brows, erows] = this.scanRefs(16, 16)
    out.push('blocks', ...brows, 'entities', ...erows, 'chests')
    const me = this.me()
    this.chests.forEach((c, i) => {
      const pl = this.places.find(([, q]) => bdist(q, c) <= 3)
      const label = pl ? `@${pl[0]} ` : ''
      const items = this.chestInv.get(pkey(c)) || []
      const agg = []
      for (const [it, n] of items) { const e = agg.find(x => x[0] === it); if (e) e[1] += n; else agg.push([it, n]) }
      agg.sort((p, q) => q[1] - p[1])
      const summary = agg.slice(0, 3).map(([it, n]) => `${it} ${n}`).join(', ')
      out.push(`$c${i} ${label}${Math.round(bdist(c, me))}m "${summary || 'empty'}" ${items.length}/27`)
    })
    if (this.focus != null && this.projects[this.focus]) {
      const p = this.projects[this.focus]
      const nx = p.milestones.find(m => !m.done)
      out.push(`goal ${p.name} : ${p.goal}${nx ? ` ; next milestone ${nx.name}` : ''}`)
    }
    out.push('</obs>')
    this.obsNight = this.isNight()
    this.obsHp = Math.ceil(bot.health)
    return out.join('\n')
  }

  // mid (probe mode, during an action): HP only when it drops; an observed hostile getting closer (16/8/4 m) is
  // reported again (`$e3 zombie 6m NW hp 20`)
  hostileBucket (e, mp) {
    if (!e || !LIVING.has(e.type) || !D.hostile.has(e.name)) return null
    const d = e.position.distanceTo(mp)
    return d <= 4 ? 3 : d <= 8 ? 2 : d <= 16 ? 1 : 0
  }

  delta (mid = false) {
    const mp = this.bot.entity.position
    const parts = []
    for (let i = 0; i < this.obsEnts.length; i++) {
      const id = this.obsEnts[i]
      if (id == null) continue
      const e = this.bot.entities[id]
      const alive = e && e.isValid !== false && (e.name === 'item' || e.position.distanceTo(mp) <= 40)
      if (!alive) { this.obsEnts[i] = null; parts.push(`-$e${i}`) }
    }
    const known = new Set(this.obsEnts.filter(x => x != null))
    const fresh = this.living()
      .filter(e => !known.has(e.id) && (e.type === 'player' || !D.hostile.has(e.name) || Math.abs(e.position.y - mp.y) <= 5.5 || e.name === 'phantom' || e.name === 'ghast' || e.name === 'blaze'))
      .map(e => [e.position.distanceTo(mp), e]).filter(x => x[0] <= 24).sort((a, b) => a[0] - b[0])
    for (const [, e] of fresh.slice(0, 4)) {
      if (this.obsEnts.length >= 32) break
      const i = this.obsEnts.length
      this.obsEnts.push(e.id)
      parts.push(`+$e${i} ${this.entText(e)}`)
      const b = this.hostileBucket(e, mp)
      if (b != null) this.obsHb.set(e.id, b)
    }
    if (mid) {
      for (let i = 0; i < this.obsEnts.length; i++) {
        const id = this.obsEnts[i]
        if (id == null) continue
        const e = this.bot.entities[id]
        const b = this.hostileBucket(e, mp)
        if (b == null) continue
        const old = this.obsHb.get(id) ?? 0
        if (b > old) { parts.push(`$e${i} ${this.entText(e)}`); this.obsHb.set(id, b) } else if (b + 1 < old) this.obsHb.set(id, b)
      }
    }
    const night = this.isNight()
    if (night !== this.obsNight) { parts.push(night ? 'night' : 'day'); this.obsNight = night }
    const hp = Math.ceil(this.bot.health)
    if (Math.abs(hp - this.obsHp) >= 1 && (!mid || hp < this.obsHp)) { parts.push(`hp ${hp}`); this.obsHp = hp }
    return parts.length ? `<d> ${parts.join(' ; ')}` : null
  }

  // Same as sim/m2x.py World.do: one segment line -> the stream lines the code would append.
  async do (line, parse) {
    const p = parse.parseSegment(line, null)
    if (!p.ok) return { lines: [`<res> invalid 0s | ${p.error}`], out: this.invalid(p.error) }
    const ast = p.ast
    const out = await this.runSegment(ast)
    const lines = []
    if (out.res) lines.push(out.res)
    const drained = this.drainEvents()
    for (const e of out.events || []) if (!drained.includes(e)) drained.push(e)
    for (const e of drained) lines.push(`<ev> ${e}`)
    if (ast.seg === 'act') for (const i of out.failed_expect) lines.push(`<ev> surprise ${fmtCond(ast.expect.conds[i])}`)
    const d = this.delta()
    if (d) lines.push(d)
    return { lines, out }
  }

  // ================================================================== scenario setup (same commands as sim/src/lib.rs::setup)
  async cmd (c, wait = 150) { this.bot.chat(c.startsWith('/') ? c : '/' + c); await sleep(wait) }

  async setup (v) {
    const bot = this.bot
    const me = bot.username
    const P = k => v[k] && v[k].length === 3 ? v[k].map(Number) : null
    switch (v.cmd) {
      case 'give': {
        const item = v.item === 'potion' ? 'potion[potion_contents={potion:"minecraft:water"}]' : v.item
        return this.cmd(`/give ${me} ${item} ${v.n ?? 1}`, 250)
      }
      case 'clear_inv': return this.cmd(`/clear ${me}`, 250)
      case 'armor': {
        const ar = D.armor.get(v.item)
        if (!ar) throw new Error('not armor')
        return this.cmd(`/item replace entity ${me} armor.${['head', 'chest', 'legs', 'feet'][ar[0]]} with ${v.item}`, 250)
      }
      case 'time': return this.cmd(`/time set ${v.t ?? 1000}`, 250)
      case 'tp': {
        const p = P('pos'); if (!p) throw new Error('tp needs pos')
        await this.cmd(`/tp ${me} ${p[0] + 0.5} ${p[1]} ${p[2] + 0.5} 0 0`, 300)
        for (let k = 0; k < 40 && bdist(this.me(), p) > 1.5; k++) await sleep(100)
        try { await bot.waitForChunksToLoad() } catch {}
        await sleep(300)
        return
      }
      case 'xp': return this.cmd(`/experience set ${me} ${Math.min(1000, Math.max(0, Math.trunc(v.level ?? 0)))} levels`, 250)
      case 'spawn_point': { const p = P('pos') ?? this.me(); return this.cmd(`/spawnpoint ${me} ${p.join(' ')}`) }
      case 'hp': {
        await this.cmd(`/effect give ${me} instant_health 1 10 true`, 400)
        const want = v.v ?? 20
        if (want < 20) await this.cmd(`/damage ${me} ${20 - want} minecraft:generic`, 400)
        this.lastHealth = bot.health
        return
      }
      case 'food': {
        const want = v.v ?? 20
        await this.cmd(`/effect give ${me} saturation 1 255 true`, 400)
        if (want < 20) {
          const prevDiff = bot.game?.difficulty || this.serverDifficulty || null
          const needSwitch = !prevDiff || prevDiff === 'peaceful'
          if (needSwitch) await this.cmd('/difficulty easy', 200)   // peaceful refills the hunger bar: the drain would never stick
          try {
            await this.cmd(`/effect give ${me} hunger 60 255 true`)
            const t = Date.now()
            while (bot.food > want && Date.now() - t < 30000) await sleep(100)
          } finally {
            await this.cmd(`/effect clear ${me} hunger`)
            if (needSwitch && prevDiff && prevDiff !== 'easy') {
              await this.cmd(`/difficulty ${prevDiff}`, 200)
            }
          }
        }
        return
      }
      case 'sat': return   // no command sets saturation directly; ignored on the server
      case 'rain': return this.cmd(`/weather ${v.on === false ? 'clear' : 'rain'}`, 300)
      case 'peaceful': {
        const diff = v.on === false ? 'easy' : 'peaceful'
        this.serverDifficulty = diff
        return this.cmd(`/difficulty ${diff}`, 300)
      }
      case 'spawning': return this.cmd(`/gamerule spawn_monsters ${v.on !== false}`, 200)
      case 'interrupts': this.interrupts = { hurt: !!v.hurt, hostile: Number(v.hostile ?? 0) }; return
      case 'probe': this.probe = { on: v.on ?? true, halt: Number(v.halt ?? 0), at: Number(v.at ?? 0), after: Number(v.after ?? 0) }; return
      case 'spawn': {
        if (v.mob === 'player') throw new Error('cannot spawn a player on the server')
        let p = P('pos')
        if (!p) { const m = this.me(); p = [m[0] + Number(v.dist ?? 8), m[1], m[2]] }
        const fields = []
        if (v.baby) fields.push('Age:-24000')
        const rawAggro = typeof v.aggro === 'string' && v.aggro.trim()
          ? v.aggro.trim()
          : (typeof v.target === 'string' && v.target.trim()
              ? v.target.trim()
              : (v.aggro ? me : null))
        const aggroTarget = rawAggro && /^[A-Za-z0-9_]{1,32}$/.test(rawAggro) ? rawAggro : null
        if (aggroTarget) {
          fields.push('PersistenceRequired:1b', 'Tags:["m2x_aggro"]', 'attributes:[{id:"minecraft:follow_range",base:48.0d}]')
        }
        if (v.mob === 'villager') {
          const profession = v.profession ?? 'farmer'
          const offers = D.mc.farm.trades[profession]
          if (!offers) throw new Error(`unknown profession ${profession}`)
          const recipes = offers.map(([input, cost, output, count]) =>
            `{buy:{id:"minecraft:${input}",count:${cost}},sell:{id:"minecraft:${output}",count:${count}},maxUses:100000,priceMultiplier:0.0f}`)
          fields.push(`VillagerData:{profession:"minecraft:${profession}",type:"minecraft:plains",level:1}`,
            `Offers:{Recipes:[${recipes.join(',')}]}`)
        }
        await this.cmd(`/summon ${v.mob} ${p[0] + 0.5} ${p[1]} ${p[2] + 0.5} {${fields.join(',')}}`, 300)
        if (aggroTarget) {
          await this.cmd(`/damage @e[tag=m2x_aggro,limit=1,sort=nearest] 0.1 minecraft:player_attack by ${aggroTarget}`, 150)
          await this.cmd('/tag @e[tag=m2x_aggro] remove m2x_aggro', 100)
        }
        return
      }
      case 'clear_mobs':
        await this.cmd('/kill @e[type=!player,type=!item]', 300)
        return this.cmd('/kill @e[type=item]', 300)   // the killed animals' loot too (it piled up between episodes)
      case 'clear_items': return this.cmd(`/kill @e[type=item${v.r ? `,distance=..${v.r}` : ''}]`, 300)
      case 'chat_halt': this.chatHalt = v.on !== false; return
      case 'move_player': {
        const p = P('pos'); if (!p) throw new Error('move_player needs pos')
        return this.cmd(`/tp ${v.name} ${p[0] + 0.5} ${p[1]} ${p[2] + 0.5}`, 200)
      }
      case 'despawn_player': return
      case 'player_hp': return
      case 'chest_add': {
        const p = P('pos'); if (!p) throw new Error('chest_add needs pos')
        const k = pkey(p)
        const inv = this.chestInv.get(k) || []
        const delta = Number(v.n ?? 1)
        if (delta > 0) inv.push([v.item, delta])
        else if (delta < 0) {
          let rem = -delta
          for (const slot of inv) {
            if (slot[0] === v.item && rem > 0) { const t = Math.min(rem, slot[1]); slot[1] -= t; rem -= t }
          }
        }
        this.chestInv.set(k, inv.filter(s => s[1] > 0))
        return
      }
      case 'setblock': {
        const p = P('pos'); if (!p) throw new Error('setblock needs pos')
        const max = CROPS.get(v.block)
        if (v.age != null && (!Number.isInteger(v.age) || max == null || v.age < 0 || v.age > max)) throw new Error('invalid crop age')
        const state = v.age == null ? '' : `[age=${v.age}]`
        await this.cmd(`/setblock ${p.join(' ')} ${v.block}${state}`)
        if (v.block === 'chest') this.addChest(p)
        return
      }
      case 'chest': {
        const p = P('pos'); if (!p) throw new Error('chest needs pos')
        await this.cmd(`/setblock ${p.join(' ')} air`)
        await this.cmd(`/setblock ${p.join(' ')} chest`)
        const items = []
        for (const [i, [name, n]] of (v.items || []).entries()) {
          await this.cmd(`/item replace block ${p.join(' ')} container.${i} with ${name} ${n ?? 1}`)
          items.push([name, n ?? 1])
        }
        if (!this.chests.some(c => pkey(c) === pkey(p))) this.chests.push(p)
        this.chestInv.set(pkey(p), items)
        return
      }
      case 'mark': {
        const p = P('pos') ?? this.me()
        this.places = this.places.filter(x => x[0] !== v.name)
        this.places.push([v.name, p])
        return
      }
      case 'clear_events': this.events = []; this.chat = []; return
      case 'fill': {   // executor + simulator extension for mirrored scenarios
        const a = P('from'), b = P('to')
        if (!a || !b) throw new Error('fill needs from and to')
        const [x0, x1] = [Math.min(a[0], b[0]), Math.max(a[0], b[0])]
        const [y0, y1] = [Math.min(a[1], b[1]), Math.max(a[1], b[1])]
        const [z0, z1] = [Math.min(a[2], b[2]), Math.max(a[2], b[2])]
        const layer = (x1 - x0 + 1) * (z1 - z0 + 1)
        const step = Math.max(1, Math.floor(32768 / layer))
        for (let y = y0; y <= y1; y += step) await this.cmd(`/fill ${x0} ${y} ${z0} ${x1} ${Math.min(y + step - 1, y1)} ${z1} ${v.block}`, 200)
        return
      }
      case 'command': return this.cmd(v.c, v.wait ?? 200)   // executor only: raw server command
      case 'reset_memory': {
        const fresh = new Executor(bot, { log: this.log, onStateChange: this.onStateChange })
        for (const k of ['places', 'chests', 'chestInv', 'routines', 'blueprints', 'builds', 'projects', 'focus', 'notes', 'tasks', 'keep', 'explored', 'obsBlocks', 'obsEnts', 'events', 'chat', 'interrupts', 'placed', 'lastDeath', 'eyeThrows', 'portals']) this[k] = fresh[k]
        try { this.onStateChange() } catch {}
        return
      }
    }
    throw new Error(`unknown setup cmd ${v.cmd}`)
  }

  storedCounts () {   // like the simulator's `stored`: items in the known chests, as last seen
    const out = {}
    for (const inv of this.chestInv.values()) for (const [n, k] of inv) out[n] = (out[n] || 0) + k
    return out
  }

  state () {
    const bot = this.bot
    const inv = {}
    for (const i of this.invItems()) inv[i.name] = (inv[i.name] || 0) + i.count
    const dim = this.dimension()
    return {
      pos: this.me(), dim, dimension: dim,
      hp: bot.health, food: bot.food, sat: bot.foodSaturation, xp: bot.experience?.points ?? 0,
      t: bot.time.time, day: Math.floor(bot.time.time / DAY) + 1, tod: this.tod(), night: this.isNight(), light: this.light(),
      inv, armor: this.worn(), held: this.heldName(), hostile: this.hostileDist(),
      chests: this.chests.length, chestsPos: this.chests, chestInv: Object.fromEntries(this.chestInv),
      places: this.places, routines: [...this.routines.keys()], blueprints: [...this.blueprints.keys()],
      lastDeath: this.lastDeath, eyeThrows: this.eyeThrows, portals: this.portals,
      chat: this.chat, stats: { deaths: this.deaths || 0 },
      stored: this.storedCounts(), placed: [...this.placed].filter(k => { const b = this.blockName(k.split(',').map(Number)); return b && b !== 'air' }).length
    }
  }
}

module.exports = { Executor, Halt, fmtDur }
