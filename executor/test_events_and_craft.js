'use strict'
const assert = require('assert')
const path = require('path')
const parse = require(path.join(__dirname, '..', 'dsl', 'parse.js'))
const { Executor } = require('./executor')

function makeMockBot () {
  return {
    username: 'Maax',
    health: 20,
    food: 20,
    foodSaturation: 5,
    oxygenLevel: 20,
    isRaining: false,
    time: { time: 0, timeOfDay: 1000, age: 100 },
    entity: {
      position: { x: 0, y: 64, z: 0, offset: (dx, dy, dz) => ({ x: dx, y: 64 + dy, z: dz }), distanceTo: () => 2 },
      yaw: 0, pitch: 0, onGround: true, isInWater: false, metadata: [0],
    },
    entities: {},
    players: {},
    inventory: { items: () => [], emptySlotCount: () => 36 },
    registry: { itemsByName: {}, blocksByName: {}, items: {}, biomes: {} },
    blockAt: () => ({ name: 'air', biome: null }),
    findBlocks: () => [],
    chat: () => {},
    _client: { on: () => {} },
  }
}

async function main () {
  const bot = makeMockBot()
  const ex = new Executor(bot, { log: () => {} })

  // 1) Queued death event survives do("<say> ...") instead of being wiped
  ex.events.push('died skeleton at (1,64,1)')
  const rSay = await ex.do('<say> salut', parse)
  assert(rSay.lines.some(l => l === '<ev> died skeleton at (1,64,1)'), `Expected died event in say output, got: ${JSON.stringify(rSay.lines)}`)
  assert.strictEqual(ex.events.length, 0, 'events must be drained after do()')

  // 2) drainEvents() drains queued deaths atomically when do() is skipped
  ex.events.push('died drowned at (2,62,3)')
  const drained = ex.drainEvents()
  assert.deepStrictEqual(drained, ['died drowned at (2,62,3)'])
  assert.strictEqual(ex.events.length, 0)

  // 3) query recipe stone_pickaxe returns cobblestone in top 2 (not only cobbled_deepslate + blackstone)
  const recOut = ex.query({ verb: 'recipe', args: { item: { name: 'stone_pickaxe' } } })
  assert(recOut.includes('cobblestone'), `Expected cobblestone in ranked recipe output, got: ${recOut}`)

  // 4) Standalone vCraft crafting_table fails missing_items even when a table is nearby,
  //    while inside seq[...] (_inSeq > 0) it reuses cleanly.
  ex.nearbyStationPos = () => [2, 64, 0]
  let threw = false
  try {
    await ex.vCraft({ item: { name: 'crafting_table' }, n: 1 })
  } catch (e) {
    threw = e && e.cause === 'missing_items'
  }
  assert(threw, 'Standalone vCraft crafting_table with empty inv must fail missing_items')

  ex._inSeq = 1
  await ex.vCraft({ item: { name: 'crafting_table' }, n: 1 }) // must return cleanly (reuse)
  ex._inSeq = 0

  console.log('ALL 4 EXECUTOR REGRESSION TESTS PASSED')
}

main().catch(err => { console.error(err); process.exit(1) })
