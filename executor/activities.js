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
    if (t.mob != null) {
      const e = bot.entities[t.mob]
      if (!e) fail('no_target_known', 'creature is gone')
      return e
    }
    fail('invalid', 'needs a creature target')
  }
  const hasInfinity = item => {
    if (!item) return false
    const raw = JSON.stringify(item.components || item.nbt || '')
    return /minecraft:infinity|"infinity"/i.test(raw)
  }
  const findNearestThreat = (maxDist = 24) => {
    const me = bot.entity.position
    const projNames = new Set(['arrow', 'spectral_arrow', 'fireball', 'small_fireball', 'trident', 'llama_spit', 'shulker_bullet', 'wither_skull', 'dragon_fireball'])
    let bestProj = null
    let bestMob = null
    for (const e of Object.values(bot.entities)) {
      if (!e || e === bot.entity || !e.position) continue
      const d = e.position.distanceTo(me)
      if (d > maxDist) continue
      if (projNames.has(e.name)) {
        if (!bestProj || d < bestProj[0]) bestProj = [d, e]
      } else if (D.hostile.has(e.name)) {
        if (!bestMob || d < bestMob[0]) bestMob = [d, e]
      }
    }
    return bestProj ? bestProj[1] : (bestMob ? bestMob[1] : null)
  }
  const throwEnderEye = async () => {
    const item = need('ender_eye')
    const origin = bot.entity.position.clone()
    const before = ex.count1('ender_eye')
    const existing = new Set(
      Object.values(bot.entities)
        .filter(e => e && (e.name === 'eye_of_ender' || e.name === 'ender_eye'))
        .map(e => e.id)
    )
    await ex.hold(item)
    await bot.look(bot.entity.yaw, 0.25, true)
    bot.activateItem()
    let eyeEnt = null
    let p0 = null
    let p1 = null
    const findEnd = Date.now() + 1200
    while (Date.now() < findEnd && !eyeEnt) {
      eyeEnt = Object.values(bot.entities).find(
        e => e && !existing.has(e.id) && (e.name === 'eye_of_ender' || e.name === 'ender_eye') && e.position
      )
      if (eyeEnt) {
        p0 = eyeEnt.position.clone()
        p1 = p0.clone()
        break
      }
      await ex.spend(0.05)
    }
    if (eyeEnt) {
      const trackEnd = Date.now() + 1400
      while (Date.now() < trackEnd && bot.entities[eyeEnt.id]) {
        const cur = bot.entities[eyeEnt.id].position
        if (cur) p1 = cur.clone()
        if (p0 && p1 && Math.hypot(p1.x - p0.x, p1.z - p0.z) >= 8.0) break
        await ex.spend(0.05)
      }
    } else if (!await waitFor(() => ex.count1('ender_eye') < before, 0.8)) {
      fail('server_refused', 'ender_eye was not thrown')
    }
    let dx = (p1 && p0) ? (p1.x - p0.x) : -Math.sin(bot.entity.yaw)
    let dz = (p1 && p0) ? (p1.z - p0.z) : Math.cos(bot.entity.yaw)
    const dy = (p1 && p0) ? (p1.y - p0.y) : 0
    const horiz = Math.hypot(dx, dz)
    if (horiz < 1e-4) {
      dx = -Math.sin(bot.entity.yaw)
      dz = Math.cos(bot.entity.yaw)
    } else {
      dx /= horiz
      dz /= horiz
    }
    const yawDeg = +(Math.atan2(-dx, dz) * 180 / Math.PI).toFixed(1)
    const sinking = dy < -0.45 && horiz < 4.0
    const rec = {
      pos: coords(origin),
      vec: [+dx.toFixed(3), +dz.toFixed(3)],
      yaw: yawDeg,
      sinking,
      dim: typeof ex.dimension === 'function' ? ex.dimension() : 'overworld',
      ts: Date.now()
    }
    if (!Array.isArray(ex.eyeThrows)) ex.eyeThrows = []
    ex.eyeThrows.push(rec)
    if (ex.eyeThrows.length > 8) ex.eyeThrows = ex.eyeThrows.slice(-8)
    ex.events.push(`eye_throw pos=(${rec.pos.join(',')}) vec=(${rec.vec[0].toFixed(2)},${rec.vec[1].toFixed(2)}) yaw=${yawDeg}${sinking ? ' sinking' : ''}`)
    ex.progress++
    if (typeof ex.onStateChange === 'function') ex.onStateChange()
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
    case 'throw_eye': return throwEnderEye()
    case 'use': {
      const requested = itemIds(a.item)
      const item = requested.find(n => ex.count1(n))
      if (!item) fail(requested.some(n => n.endsWith('_hoe') || n === 'flint_and_steel') ? 'missing_tool' : 'missing_items', 'required item is missing')
      if (item === 'ender_eye') {
        if (a.on) {
          let q = null
          try { q = blockTarget(a.on) } catch {}
          if (q && name(q) === 'end_portal_frame') {
            const props = block(q)?.getProperties?.() || {}
            if (props.eye === true || props.eye === 'true') return
            const before = ex.count1('ender_eye')
            await useBlock(q, 'ender_eye')
            await confirmed(() => {
              const p = block(q)?.getProperties?.() || {}
              return p.eye === true || p.eye === 'true' || ex.count1('ender_eye') < before
            }, 'ender_eye was not placed in end_portal_frame')
            return
          }
        }
        return throwEnderEye()
      }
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
      let e = null
      const tName = asName(a.target)
      if (tName === 'end_crystal' || tName === 'ender_crystal') {
        const me = bot.entity.position
        e = Object.values(bot.entities)
          .filter(x => x && (x.name === 'end_crystal' || x.name === 'ender_crystal') && x.position && x.position.distanceTo(me) <= 75)
          .sort((p, q) => p.position.distanceTo(me) - q.position.distanceTo(me))[0]
        if (!e) fail('no_target_known', 'no end_crystal within 75m')
      } else {
        e = entityTarget(a.target)
      }
      if (e.type === 'player') fail('invalid', 'will not shoot a player')
      const weapon = need(ex.count1('bow') ? 'bow' : 'crossbow', 'missing_tool')
      await ex.hold(weapon)
      const crossbow = weapon === 'crossbow'
      const infinity = !crossbow && hasInfinity(bot.heldItem)
      const projSpeed = crossbow ? 63.0 : 53.0
      const aim = async () => {
        const start = bot.entity.position.offset(0, bot.entity.eyeHeight ?? 1.62, 0)
        const baseDst = e.position.offset(0, (e.height ?? 1.2) * 0.6, 0)
        const rawDelta = baseDst.minus(start)
        const d = rawDelta.norm()
        if (d > 75 || (d > 0 && d <= 48 && bot.world.raycast(start, rawDelta.scaled(1 / d), Math.max(0.5, d - 1.0)))) {
          fail('unreachable', 'target outside clear bow range (75m max)')
        }
        // Velocity lead (entity.velocity is blocks/tick, clamped to <= 8m) + horizontal gravity arc
        const tFlight = d / projSpeed
        let leadX = 0, leadY = 0, leadZ = 0
        if (e.velocity) {
          const lx = (e.velocity.x || 0) * tFlight * 20
          const ly = (e.velocity.y || 0) * tFlight * 20
          const lz = (e.velocity.z || 0) * tFlight * 20
          const lNorm = Math.hypot(lx, ly, lz)
          const scale = lNorm > 8.0 ? 8.0 / lNorm : 1.0
          leadX = lx * scale
          leadY = ly * scale
          leadZ = lz * scale
        }
        const leadDst = baseDst.offset(leadX, leadY, leadZ)
        const dh = Math.hypot(leadDst.x - start.x, leadDst.z - start.z)
        const dropComp = 0.0052 * dh * dh
        await bot.lookAt(leadDst.offset(0, dropComp, 0), true)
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
        if (infinity) {
          ex.progress++
        } else {
          await confirmed(() => ex.count1('arrow') < arrows || (crossbow && !loaded()), 'arrow was not fired')
        }
        await ex.spend(0.35)
      }
      await ex.pickupNear(5)
      return
    }
    case 'shield': {
      const offSlot = bot.inventory?.slots?.[45]
      let inOffHand = offSlot?.name === 'shield'
      if (!inOffHand) {
        const shItem = bot.inventory.items().find(i => i.name === 'shield')
        if (!shItem) fail('missing_tool', 'needs shield')
        try {
          await bot.equip(shItem, 'off-hand')
          inOffHand = true
        } catch {
          await ex.hold('shield')
          inOffHand = false
        }
      }
      const aimAtThreat = async () => {
        const th = findNearestThreat(24)
        if (th && th.position) {
          await bot.lookAt(th.position.offset(0, (th.height ?? 1.0) * 0.6, 0), true)
        } else {
          await bot.lookAt(bot.entity.position.offset(-Math.sin(bot.entity.yaw) * 3, bot.entity.eyeHeight ?? 1.62, Math.cos(bot.entity.yaw) * 3), true)
        }
      }
      await aimAtThreat()
      bot.activateItem(inOffHand)
      const totalDur = Math.max(0.2, num(a.dur) ?? 3)
      const endAt = Date.now() + totalDur * 1000
      try {
        while (Date.now() < endAt) {
          await ex.spend(Math.min(0.25, Math.max(0.05, (endAt - Date.now()) / 1000)))
          await aimAtThreat()
        }
      } finally {
        bot.deactivateItem()
      }
      ex.progress++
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
