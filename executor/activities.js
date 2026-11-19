const { Vec3 } = require('vec3')
const D = require('./data')

const up = ([x, y, z]) => [x, y + 1, z]
const down = ([x, y, z]) => [x, y - 1, z]
const coords = p => [Math.floor(p.x), Math.floor(p.y), Math.floor(p.z)]
const position = p => new Vec3(...p)
const distance = (a, b) => position(a).distanceTo(position(b))
const table = () => D.mc.farm
const faces = [[0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0]]

function entityState (bot, entity, key) {
  const index = bot.registry.entitiesByName[entity.name]?.metadataKeys?.indexOf(key) ?? -1
  return index < 0 ? undefined : entity.metadata?.[index]
}
const isBaby = (bot, e) => !!entityState(bot, e, 'baby')
const isShorn = (bot, e) => !!(entityState(bot, e, 'wool') & 16)
const isLeashed = (bot, e) => e.vehicle?.id === bot.entity.id
const isTamed = (bot, e) => e.name === 'wolf' && !!(entityState(bot, e, 'flags') & 4)
const burning = bot => !!(entityState(bot, bot.entity, 'shared_flags') & 1)

const animalMemory = new WeakMap()
function animalTimers (e) {
  if (!animalMemory.has(e)) animalMemory.set(e, { ready: 0, love: 0 })
  return animalMemory.get(e)
}

async function runActivity (ex, verb, a, { fail, itemIds, num, nArg, asName }) {
  const bot = ex.bot
  const block = p => bot.blockAt(position(p))
  const name = p => ex.blockName(p)
  const need = (item, cause = 'missing_items') => {
    if (!item || !ex.count1(item)) fail(cause, `needs ${item ?? 'an item'}`)
    return item
  }
  const owned = (key, cause) => need(itemIds(a[key]).find(item => ex.count1(item)), cause)
  const count = nArg(a, 'n', 1)
  const target = value => {
    if (!value) fail('no_target_known', 'needs a target')
    return ex.resolve(value)
  }
  const blockTarget = value => {
    const t = target(value)
    if (!t.pos) fail('invalid', 'needs a block target')
    return t.pos
  }
  const entityTarget = value => {
    const t = target(value)
    if (!t.mob) fail('invalid', 'needs a creature target')
    const e = bot.entities[t.mob]
    if (!e) fail('no_target_known', 'creature is gone')
    return e
  }
  const waitFor = async (predicate, seconds = 1) => {
    const end = Date.now() + seconds * 1000
    while (!predicate()) {
      if (Date.now() >= end) return false
      await ex.spend(0.05)
    }
    return true
  }
  const confirmed = async (predicate, note) => {
    if (!await waitFor(predicate)) fail('server_refused', note)
    ex.progress++
  }
  const reach = async q => {
    if (distance(ex.me(), q) > 4) await ex.goto(q, 4)
    if (!block(q)) fail('no_target_known', 'block is outside loaded terrain')
  }
  const interact = async (e, item, approach = true) => {
    if (approach) await ex.approach({ mob: e.id }, 2.5)
    if (!bot.entities[e.id]) fail('no_target_known', 'creature is gone')
    await ex.hold(item)
    await bot.activateEntity(e)
  }
  const consumeOn = async (e, item) => {
    const stock = ex.count1(item)
    await interact(e, item)
    if (!await waitFor(() => ex.count1(item) < stock)) fail('server_refused', 'animal declined the item')
  }
  const useBlock = async (q, item) => {
    await reach(q)
    if (item) await ex.hold(item)
    await bot.activateBlock(block(q))
  }
  const soilForCane = q => ['grass_block', 'dirt', 'sand'].includes(name(q)) &&
    faces.filter(([, dy]) => dy === 0).some(([dx, , dz]) => name([q[0] + dx, q[1], q[2] + dz]) === 'water')
  const cropByBlock = Object.entries(table().crops)
  const planting = seed => table().crops[seed]?.[0] ??
    (seed === 'sugar_cane' || seed.endsWith('_sapling') ? seed : null)
  const placeSeed = async (q, seed) => {
    const crop = planting(seed)
    if (!crop) fail('invalid', 'item cannot be planted')
    const suitable = p => table().crops[seed] ? name(p) === 'farmland'
      : seed === 'sugar_cane' ? soilForCane(p) : ['dirt', 'grass_block'].includes(name(p))
    const soil = suitable(q) ? q : down(q)
    if (!suitable(soil) || !D.isAir(name(up(soil)))) fail('no_target_known', 'needs empty space above suitable soil')
    await useBlock(soil, need(seed))
    await confirmed(() => name(up(soil)) === crop, 'planting failed')
  }
  const pour = async (q, item, { stationary = false } = {}) => {
    if (!stationary) await reach(q)
    if (!D.isAir(name(q))) fail('unreachable', 'liquid destination is occupied')
    const support = faces.map(face => [q.map((c, i) => c + face[i]), face])
      .find(([p]) => D.solid(name(p)))
    if (!support) fail('unreachable', 'nothing to place liquid against')
    const [p, face] = support
    await ex.hold(item)
    await bot.lookAt(position(p).offset(...face.map(n => 0.5 - n * 0.49)), true)
    bot.activateItem()
    await confirmed(() => name(q) === item.replace('_bucket', ''), 'bucket did not place liquid')
  }
  const bonemeal = async (q, item) => {
    const initial = block(q)
    const age = initial?.getProperties().age
    const row = cropByBlock.find(([, [crop]]) => crop === initial?.name)?.[1]
    if ((!row && !initial?.name.endsWith('_sapling')) || (row && age >= row[1])) {
      fail('no_target_known', 'needs an immature crop or sapling')
    }
    await reach(q)
    if (item === 'bone') {
      const recipe = bot.recipesFor(bot.registry.itemsByName.bone_meal.id, null, 3, null)[0]
      if (!recipe) fail('missing_items', 'needs one bone')
      await ex.guard(bot.craft(recipe, 1, null))
    }
    const before = ex.count1('bone_meal')
    await useBlock(q, 'bone_meal')
    await confirmed(() => ex.count1('bone_meal') < before, 'bone meal was not applied')
  }

  switch (verb) {
    case 'plant': {
      const seed = owned('seed')
      for (const p of ex.posset(a.at)) await placeSeed(p, seed)
      return
    }
    case 'harvest': {
      if (!count) return
      const [blocks, fixed] = ex.targetBlocks(a.crop)
      const plants = cropByBlock.filter(([, [crop]]) => blocks.includes(crop))
      if (!plants.length) fail('no_target_known', 'no mature crop nearby')
      for (let done = 0; done < count; done++) {
        const candidates = fixed ? [fixed] : ex.findBlocks(ex.me(), plants.map(([, [crop]]) => crop), 32, 256)
        const q = candidates.find(p => {
          const crop = block(p)
          return plants.some(([, [n, max]]) => n === crop?.name && crop.getProperties().age >= max)
        })
        if (!q) fail('no_target_known', 'no mature crop nearby')
        const seed = plants.find(([, [n]]) => n === name(q))[0]
        if (!await ex.mineAt(q, null)) fail('no_target_known', 'crop is gone')
        ex.progress++
        if (asName(a.replant) === 'yes') {
          await placeSeed(down(q), seed)
          ex.progress--
        }
      }
      return
    }
    case 'bonemeal': return bonemeal(blockTarget(a.target), need('bone_meal'))
    case 'use': {
      const requested = itemIds(a.item)
      const item = requested.find(n => ex.count1(n))
      if (!item) fail(requested.some(n => n.endsWith('_hoe') || n === 'flint_and_steel') ? 'missing_tool' : 'missing_items', 'required item is missing')
      const q = blockTarget(a.on)
      const current = name(q)
      if (item.endsWith('_hoe')) {
        if (!['grass_block', 'dirt'].includes(current) || !D.isAir(name(up(q)))) fail('no_target_known', 'needs bare dirt or grass')
        await useBlock(q, item)
        await confirmed(() => name(q) === 'farmland', 'soil was not tilled')
      } else if (item === 'bucket') {
        if (!D.isLiquid(current) || block(q).getProperties().level !== 0) fail('no_target_known', 'needs a liquid source')
        await reach(q)
        const liquid = `${current}_bucket`
        const full = ex.count1(liquid)
        await ex.hold(item)
        await bot.lookAt(position(q).offset(0.5, 0.5, 0.5), true)
        bot.activateItem()
        await confirmed(() => ex.count1(liquid) > full, 'bucket was not filled')
      } else if (item === 'water_bucket' || item === 'lava_bucket') {
        await pour(D.isAir(current) ? q : up(q), item)
      } else if (item === 'flint_and_steel') {
        const fire = D.isAir(current) ? q : up(q)
        if (!D.isAir(name(fire)) || !D.solid(name(down(fire)))) fail('unreachable', 'no space for placement')
        await useBlock(down(fire), item)
        await confirmed(() => ['fire', 'soul_fire', 'nether_portal'].includes(name(fire)), 'block did not ignite')
      } else if (item === 'bone_meal' || item === 'bone') {
        await bonemeal(q, item)
      } else {
        fail('invalid', 'item has no implemented interaction here')
      }
      return
    }
    case 'breed': case 'feed': case 'shear': case 'milk': case 'lead': case 'tame': {
      if (verb === 'breed' && !count) return
      const e = entityTarget(a.target)
      const species = e.name
      const foods = table().feed[species] ?? []
      if (verb === 'feed') {
        const item = owned('item')
        if (!foods.includes(item)) fail('invalid', 'wrong food for animal')
        const timer = animalTimers(e)
        const heals = isTamed(bot, e) && entityState(bot, e, 'health') < 40
        if (!isBaby(bot, e) && !heals && (timer.ready > ex.now() || timer.love > ex.now() ||
          (species === 'wolf' && !isTamed(bot, e)))) fail('no_target_known', 'animal cannot be fed now')
        await consumeOn(e, item)
        if (!isBaby(bot, e) && !heals && ex.now() >= timer.ready) timer.love = ex.now() + 600
        for (const other of ex.living()) {
          const peer = animalTimers(other)
          if (other.id !== e.id && other.name === species && other.position.distanceTo(e.position) <= 6 &&
              peer.love > ex.now() && timer.love > ex.now()) {
            timer.ready = peer.ready = ex.now() + 6000
            timer.love = peer.love = 0
            break
          }
        }
        ex.progress++
      } else if (verb === 'breed') {
        if (!foods.length) fail('invalid', 'animal cannot breed')
        const eligible = other => other.name === species && !isBaby(bot, other) &&
          (species !== 'wolf' || isTamed(bot, other)) &&
          animalTimers(other).ready <= ex.now() && animalTimers(other).love <= ex.now()
        for (let done = 0; done < count; done++) {
          const herd = ex.living().filter(other => eligible(other) &&
            other.position.distanceTo(bot.entity.position) <= 32)
            .sort((p, q) => p.position.distanceTo(bot.entity.position) - q.position.distanceTo(bot.entity.position))
          const first = done === 0 ? e : herd[0]
          if (!first || !eligible(first)) fail('no_target_known', 'animal is too young or on cooldown')
          const second = herd.find(other => other.id !== first.id && other.position.distanceTo(first.position) <= 6)
          if (!second) fail('no_target_known', 'needs a second nearby adult')
          if (ex.count(foods) < 2) fail('missing_items', 'needs two breeding foods')
          const babies = new Set(ex.living().map(other => other.id))
          for (const parent of [first, second]) {
            const food = foods.find(item => ex.count1(item))
            if (!food) fail('missing_items', 'needs breeding food')
            await consumeOn(parent, food)
          }
          for (const parent of [first, second]) animalTimers(parent).ready = ex.now() + 6000
          if (!await waitFor(() => ex.living().some(other => other.name === species && !babies.has(other.id) &&
            other.position.distanceTo(first.position) <= 10 && isBaby(bot, other)), 8)) {
            fail('server_refused', 'animals did not breed')
          }
          ex.progress++
        }
      } else if (verb === 'shear') {
        if (species !== 'sheep') fail('invalid', 'needs a sheep')
        const shears = need('shears', 'missing_tool')
        if (isShorn(bot, e) || isBaby(bot, e)) fail('no_target_known', 'needs an unshorn adult sheep')
        await interact(e, shears)
        await confirmed(() => isShorn(bot, e), 'sheep was not shorn')
        await ex.pickupNear(4)
      } else if (verb === 'milk') {
        if (species !== 'cow') fail('invalid', 'needs a cow')
        const bucket = need('bucket')
        if (isBaby(bot, e)) fail('no_target_known', 'needs an adult cow')
        const before = ex.count1('milk_bucket')
        await interact(e, bucket)
        await confirmed(() => ex.count1('milk_bucket') > before, 'cow was not milked')
      } else if (verb === 'lead') {
        if (!foods.length) fail('invalid', 'animal cannot be led')
        if (isLeashed(bot, e)) {
          await ex.approach({ mob: e.id }, 2.5)
          await bot.unequip('hand')
          await bot.activateEntity(e)
          await confirmed(() => !isLeashed(bot, e), 'lead was not detached')
          await ex.pickupNear(4)
        } else {
          await consumeOn(e, need('lead'))
          ex.progress++
        }
      } else {
        if (species !== 'wolf') fail('invalid', 'needs a wolf')
        if (isTamed(bot, e)) fail('no_target_known', 'wolf is already tamed')
        while (!isTamed(bot, e)) {
          await consumeOn(e, need('bone'))
          ex.progress++
          await waitFor(() => isTamed(bot, e), 0.25)
        }
      }
      return
    }
    case 'shoot': {
      if (!count) return
      const e = entityTarget(a.target)
      if (e.type === 'player') fail('invalid', 'will not shoot a player')
      const weapon = need(ex.count1('bow') ? 'bow' : 'crossbow', 'missing_tool')
      await ex.hold(weapon)
      const crossbow = weapon === 'crossbow'
      const aim = async () => {
        const start = bot.entity.position.offset(0, bot.entity.eyeHeight ?? 1.62, 0)
        const dst = e.position.offset(0, (e.height ?? 1) * 0.6, 0)
        const delta = dst.minus(start)
        const d = delta.norm()
        if (d > 24 || (d > 0 && bot.world.raycast(start, delta.scaled(1 / d), d))) fail('unreachable', 'target outside clear bow range')
        await bot.lookAt(dst.offset(0, 0.004 * d * d, 0), true)
      }
      for (let done = 0; done < count; done++) {
        if (!bot.entities[e.id]) return
        const arrows = ex.count1('arrow')
        const loaded = () => bot.heldItem?.components?.some(c => c.type === 'charged_projectiles' && c.data?.projectiles?.length)
        if (!loaded()) need('arrow')
        await aim()
        if (!loaded()) {
          bot.activateItem()
          try { await ex.spend(crossbow ? 1.35 : 1.05); if (bot.entities[e.id]) await aim() } finally { bot.deactivateItem() }
        }
        if (crossbow) {
          if (!await waitFor(loaded)) fail('server_refused', 'crossbow did not load')
          bot.activateItem()
        }
        await confirmed(() => ex.count1('arrow') < arrows || (crossbow && !loaded()), 'arrow was not fired')
        await ex.spend(0.35)
      }
      await ex.pickupNear(5)
      return
    }
    case 'shield': {
      await ex.hold(need('shield', 'missing_tool'))
      await bot.lookAt(bot.entity.position.offset(0, bot.entity.eyeHeight ?? 1.62, -1), true)
      bot.activateItem()
      try { await ex.spend(num(a.dur) ?? 3) } finally { bot.deactivateItem() }
      return
    }
    case 'water_bucket_save': {
      const item = need('water_bucket')
      if (bot.entity.onGround || bot.entity.isInWater) fail('no_target_known', 'no fall onto a dry landing')
      await ex.hold(item)
      const landing = () => {
        const [x, y, z] = ex.me()
        for (let dy = 1; dy <= 64; dy++) {
          const p = [x, y - dy, z]
          if (D.isLiquid(name(p))) return null
          if (D.solid(name(p))) return up(p)
        }
        return null
      }
      if (!landing()) fail('no_target_known', 'no fall onto a dry landing')
      for (;;) {
        const q = landing()
        if (!q || bot.entity.onGround) fail('unreachable', 'missed the landing')
        if (bot.entity.position.y + (bot.entity.eyeHeight ?? 1.62) - q[1] <= 4.2) {
          return pour(q, item, { stationary: true })
        }
        await ex.spend(0.05)
      }
    }
    case 'extinguish': {
      if (!burning(bot)) fail('no_target_known', 'not on fire')
      const water = ex.findBlocks(ex.me(), ['water'], 8, 1)[0]
      if (water) {
        await ex.goto(water, 0, { exact: true })
        if (!await waitFor(() => !burning(bot))) fail('unreachable', 'cannot enter water')
      } else {
        const item = need('water_bucket')
        const p = coords(bot.entity.position)
        if (!D.isAir(name(p))) fail('unreachable', 'cannot place water here')
        await pour(p, item)
        if (!await waitFor(() => !burning(bot))) fail('server_refused', 'fire did not go out')
      }
      return
    }
  }
  fail('invalid', `unknown action ${verb}`)
}

module.exports = { runActivity, entityState, isBaby, isShorn, isTamed }
