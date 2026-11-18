// Game knowledge shared with the simulator: sim/data/mc.json (minecraft-data 1.21.11 + hand-written smelting/fuel)
// and dsl/names.json (tags, hostile mobs). Using the same file keeps tool/food/recipe decisions identical in sim and server.
const fs = require('fs')
const path = require('path')

const ROOT = path.join(__dirname, '..')
const mc = JSON.parse(fs.readFileSync(path.join(ROOT, 'sim', 'data', 'mc.json'), 'utf8'))
const names = JSON.parse(fs.readFileSync(path.join(ROOT, 'dsl', 'names.json'), 'utf8'))

const blocks = new Map(mc.blocks.map(b => [b.name, b]))
const items = new Map(mc.items.map(i => [i.name, i]))
const itemIndex = new Map(mc.items.map((i, k) => [i.name, k]))
const recipes = new Map()
for (const r of mc.recipes) {
  if (!recipes.has(r.out)) recipes.set(r.out, [])
  recipes.get(r.out).push(r)
}
const smelt = new Map(mc.smelt.map(([i, o, food, ore]) => [i, { out: o, food, ore }]))
const fuel = new Map(mc.fuel)
const food = new Map(mc.food.map(([n, p, s]) => [n, [p, s]]))
const weapon = new Map(mc.weapons.map(([n, dmg, rate]) => [n, [dmg, rate]]))
const armor = new Map(mc.armor.map(([n, slot, pts]) => [n, [slot, pts]]))   // slot 0 head, 1 torso, 2 legs, 3 feet
const hostile = new Set(names.hostile)
const mobInfo = new Map(mc.mobs.map(([n, hp]) => [n, { hp }]))
const ARMOR_SLOTS = ['head', 'torso', 'legs', 'feet']

const itemsOf = (n, tag) => tag ? (mc.item_tags[n] || []) : (items.has(n) ? [n] : [])
const blocksOf = (n, tag) => tag ? (mc.block_tags[n] || []) : (blocks.has(n) ? [n] : [])
const isLog = n => (n.endsWith('_log') || n.endsWith('_stem')) && !n.startsWith('stripped_')
const isOre = n => n.endsWith('_ore') || n === 'ancient_debris'
const isAir = n => n === 'air' || n === 'cave_air' || n === 'void_air'
const isLiquid = n => n === 'water' || n === 'lava'
const solid = n => blocks.get(n)?.solid ?? false
const passable = n => !solid(n) && n !== 'lava'

function canHarvest (b, tool) {
  const info = blocks.get(b)
  if (!info || !info.harvest.length) return true
  return tool != null && info.harvest.includes(tool)
}

// Seconds to break block `b` with `tool` (null = hand); null if unbreakable. Same formula as the simulator.
function breakTime (b, tool) {
  const info = blocks.get(b)
  if (!info || !info.diggable || info.hardness < 0) return null
  if (info.hardness === 0) return 0.05
  const speed = (tool != null && info.tools[tool]) || 1
  const dmg = speed / info.hardness / (canHarvest(b, tool) ? 30 : 100)
  if (dmg > 1) return 0
  return Math.ceil(1 / dmg) / 20 + 0.3
}

const TOOL_RE = /_(pickaxe|axe|shovel|hoe|sword)$|^shears$/
// Best tool among `inv` names for block `b` (null = hand), simulator scoring.
function bestTool (b, inv) {
  let best = null
  for (const t of inv) {
    if (!TOOL_RE.test(t)) continue
    const time = breakTime(b, t)
    if (time == null) continue
    const score = time - (canHarvest(b, t) ? 1000 : 0)
    if (!best || score < best[0]) best = [score, t]
  }
  const hand = (breakTime(b, null) ?? Infinity) - (canHarvest(b, null) ? 1000 : 0)
  return best && best[0] < hand ? best[1] : null
}

function bestWeapon (inv) {
  let best = null
  for (const i of inv) {
    const w = weapon.get(i)
    if (!w) continue
    const s = w[0] * Math.min(w[1], 1.6)
    if (!best || s > best[0]) best = [s, i]
  }
  return best && best[1]
}

module.exports = {
  mc, names, blocks, items, itemIndex, recipes, smelt, fuel, food, weapon, armor, hostile, mobInfo, ARMOR_SLOTS,
  itemsOf, blocksOf, isLog, isOre, isAir, isLiquid, solid, passable, canHarvest, breakTime, bestTool, bestWeapon
}
