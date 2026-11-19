// Live station workflows for Java 1.21.11. Inventory clicks and menu results
// go through Mineflayer, so the server owns item components and resource costs.
const { Vec3 } = require('vec3')
const { isBaby } = require('./activities')
const D = require('./data')

const recipeSync = new WeakMap()
function watchStationRecipes (bot) {
  if (recipeSync.has(bot)) return
  const state = { rows: [], tags: new Map() }
  recipeSync.set(bot, state)
  bot._client.on('declare_recipes', packet => {
    state.rows = packet.stoneCutterRecipes ?? []
    state.tags = new Map((packet.recipes ?? []).map(row => [row.name.replace(/^minecraft:/, ''), row.items]))
  })
}

function stonecutChoice (bot, source, output) {
  const state = recipeSync.get(bot)
  const input = bot.registry.itemsByName[source]?.id
  const result = bot.registry.itemsByName[output]?.id
  let index = 0
  for (const row of state?.rows ?? []) {
    const ids = row.input.ids ?? state.tags.get(row.input.name?.replace(/^#?minecraft:/, '')) ?? []
    if (!ids.includes(input)) continue
    const display = row.slotDisplay
    if ((display.type === 'item_stack' && display.data.itemId === result) ||
        (display.type === 'item' && display.data === result)) return index
    index++
  }
  return -1
}

const component = (item, key) => item?.components?.find(c => c.type === key)?.data
const hasEnchant = item => ['enchantments', 'stored_enchantments'].some(key => component(item, key)?.enchantments?.length)
const potionId = item => item?.name === 'potion' ? component(item, 'potion_contents')?.potionId : null
const menuNames = {
  stonecut: ['stonecutter'], smith: ['smithing_table'], enchant: ['enchanting_table'],
  repair: ['anvil', 'chipped_anvil', 'damaged_anvil'], brew: ['brewing_stand']
}

async function runStation (ex, verb, a, { fail, itemIds, num, nArg, asName }) {
  const bot = ex.bot
  const tables = D.mc.farm
  const item = (key) => {
    const ids = itemIds(a[key])
    return ids.find(name => ex.count1(name)) ?? ids[0]
  }
  const requireItem = (name, count = 1) => {
    if (!name || ex.count1(name) < count) fail('missing_items', `need ${name ?? 'ingredients'}`)
  }
  const amount = nArg(a, 'n', 1)
  if (amount === 0 && ['stonecut', 'trade', 'brew'].includes(verb)) return
  const find = (w, pred) => w.slots.slice(w.inventoryStart, w.inventoryEnd).find(it => it && pred(it))
  const waitFor = async (pred, seconds = 2) => {
    const end = Date.now() + seconds * 1000
    for (;;) {
      const value = pred()
      if (value) return value
      if (Date.now() >= end) fail('server_refused', 'station update did not arrive')
      await ex.spend(0.05)
    }
  }
  const guarded = (p) => ex.guard(p)
  const open = async pending => {
    let timer
    try {
      const limit = new Promise((resolve, reject) => {
        timer = setTimeout(() => {
          try { fail('server_refused', 'station menu did not open') } catch (err) { reject(err) }
        }, 3500)
      })
      return await guarded(Promise.race([pending, limit]))
    } catch (err) {
      if (bot.currentWindow) bot.currentWindow.close()
      throw err
    } finally { clearTimeout(timer) }
  }
  const menu = async (fn, location) => {
    const q = location ?? await ex.station(menuNames[verb])
    const block = bot.blockAt(new Vec3(...q))
    const w = await open(verb === 'enchant' ? bot.openEnchantmentTable(block) : bot.openBlock(block))
    try { await fn(w) } finally {
      if (bot.currentWindow === w) w.close()
    }
  }
  const transfer = (w, name, count, slot) => guarded(bot.transfer({
    window: w, itemType: bot.registry.itemsByName[name].id, count,
    sourceStart: w.inventoryStart, sourceEnd: w.inventoryEnd, destStart: slot, destEnd: slot + 1
  }))
  const move = (w, predicate, slot) => {
    const it = find(w, predicate)
    if (!it) fail('missing_items', 'station input missing')
    return guarded(bot.moveSlotItem(it.slot, slot))
  }
  const takeResult = async (w, slot, name) => {
    await waitFor(() => w.slots[slot]?.name === name)
    // A single normal click claims one result, even with a stack in the input.
    // Shift-click could produce more than requested.
    await guarded(bot.putAway(slot))
  }

  switch (verb) {
    case 'stonecut': {
      const input = item('input')
      requireItem(input)
      const output = itemIds(a.output).find(n => tables.stonecut[input]?.[n])
      if (!output) fail('invalid', 'unknown stonecutter recipe')
      return menu(async w => {
        const choice = stonecutChoice(bot, input, output)
        if (choice < 0) fail('server_refused', 'server stonecutter recipe not available')
        for (let done = 0; done < amount; done++) {
          if (!find(w, it => it.name === input)) fail('missing_items', `need ${input}`)
          await transfer(w, input, 1, 0)
          bot._client.write('enchant_item', { windowId: w.id, enchantment: choice })
          await takeResult(w, 1, output)
          ex.progress++
          await waitFor(() => w.slots[0] == null)
        }
      })
    }
    case 'smith': {
      const base = item('base')
      const addition = item('addition')
      const template = a.template ? item('template') : 'netherite_upgrade_smithing_template'
      for (const input of [base, addition, template]) requireItem(input)
      const result = base?.startsWith('diamond_') && base.replace('diamond_', 'netherite_')
      if (!result || !D.items.get(result)?.durability || addition !== 'netherite_ingot' || template !== 'netherite_upgrade_smithing_template') {
        fail('invalid', 'unknown smithing recipe')
      }
      return menu(async w => {
        if (w.type !== 'minecraft:smithing') fail('server_refused', 'expected smithing menu')
        // prismarine-windows still declares the pre-template layout.
        w.inventoryStart = 4
        w.inventoryEnd = 40
        w.hotbarStart = 31
        w.craftingResultSlot = 3
        await transfer(w, template, 1, 0)
        await move(w, it => it.name === base, 1)
        await transfer(w, addition, 1, 2)
        await takeResult(w, 3, result)
        ex.progress++
      })
    }
    case 'enchant': {
      const name = item('item')
      requireItem(name)
      const level = num(a.level) ?? 1
      if (!Number.isInteger(level) || level < 1 || level > 3) fail('invalid', 'enchantment slot must be 1-3')
      const group = tables.enchant[name]
      if (!group) fail('invalid', 'item cannot be enchanted')
      if (hasEnchant(ex.invItems().find(it => it.name === name))) fail('invalid', 'item is already enchanted')
      const q = await ex.station(menuNames.enchant)
      requireItem('lapis_lazuli', level)
      if (bot.experience.level < level) fail('missing_items', 'not enough experience levels')
      return menu(async w => {
        const target = find(w, it => it.name === name && !hasEnchant(it))
        if (!target) fail('invalid', 'item is already enchanted')
        await transfer(w, 'lapis_lazuli', level, 1)
        await guarded(w.putTargetItem(target))
        const need = await waitFor(() => {
          const option = w.enchantments[level - 1]
          return option?.level >= 0 && w.enchantments.every(o => o.level >= 0) ? [option.level] : null
        })
        if (!need[0] || bot.experience.level < need[0]) fail('missing_items', 'not enough experience levels')
        await guarded(w.enchant(level - 1))
        await waitFor(() => hasEnchant(w.slots[0]))
        await guarded(w.takeTargetItem())
        ex.progress++
      }, q)
    }
    case 'repair': {
      const base = item('item')
      requireItem(base)
      const materials = D.items.get(base)?.repair_with ?? []
      const addition = a.with ? item('with') : base
      requireItem(addition)
      if (!D.items.get(base)?.durability) fail('invalid', 'item cannot be repaired')
      if (addition !== base && !materials.includes(addition)) fail('invalid', 'wrong repair material')
      requireItem(addition, base === addition ? 2 : 1)
      const candidates = ex.invItems().filter(it => it.name === base)
      const canRepair = it => (component(it, 'damage') ?? it.durabilityUsed ?? 0) > 0 ||
        (addition === base && candidates.some(other => other !== it && hasEnchant(other)))
      if (!candidates.some(canRepair)) fail('invalid', 'item does not need repair')
      const q = await ex.station(menuNames.repair)
      if (!bot.experience.level) fail('missing_items', 'not enough experience levels')
      return menu(async w => {
        const target = find(w, it => it.name === base && canRepair(it))
        if (!target) fail('invalid', 'item does not need repair')
        let cost
        const onProperty = p => { if (p.windowId === w.id && p.property === 0) cost = p.value }
        bot._client.on('craft_progress_bar', onProperty)
        try {
          await guarded(bot.moveSlotItem(target.slot, 0))
          bot._client.write('name_item', { name: '' })
          if (addition === base) await move(w, it => it.name === base, 1)
          else await transfer(w, addition, 1, 1)
          await waitFor(() => cost > 0 && [cost])
          if (bot.experience.level < cost) fail('missing_items', 'not enough experience levels')
          await takeResult(w, 2, base)
          ex.progress++
        } finally { bot._client.removeListener('craft_progress_bar', onProperty) }
      }, q)
    }
    case 'brew': {
      const recipe = tables.brew[asName(a.potion)]
      if (!recipe) fail('invalid', 'unknown potion')
      const location = await ex.station(menuNames.brew)
      const ingredients = new Map([['blaze_powder', 1]])
      for (const ingredient of recipe) ingredients.set(ingredient, (ingredients.get(ingredient) ?? 0) + 1)
      for (const [name, count] of ingredients) requireItem(name, count)
      const bottles = () => ex.invItems().filter(it => potionId(it) === 0).length
      const target = Math.min(amount, bottles() + ex.count1('glass_bottle'))
      if (!target) fail('missing_items', 'needs water bottles or glass bottles')
      if (bottles() < target) {
        const source = ex.findBlocks(location, ['water'], 8, 32).find(q =>
          bot.blockAt(new Vec3(...q))?.getProperties().level === 0)
        if (!source) fail('missing_items', 'needs water to fill glass bottles')
        await ex.goto(source, 3)
        while (bottles() < target) {
          const before = bottles()
          await ex.hold('glass_bottle')
          await bot.lookAt(new Vec3(...source).offset(0.5, 0.5, 0.5), true)
          bot.activateItem()
          await waitFor(() => bottles() > before)
        }
        await ex.goto(location, 3.5)
      }
      return menu(async w => {
        if (w.slots.slice(0, 4).some(Boolean)) fail('invalid', 'brewing stand is occupied')
        const staged = new Set()
        try {
          for (let done = 0; done < amount;) {
            const batch = Math.min(3, amount - done)
            const waterBottles = w.slots.slice(w.inventoryStart, w.inventoryEnd).filter(it => potionId(it) === 0).length
            if (waterBottles < batch) fail('missing_items', 'need water bottles')
            for (let i = 0; i < batch; i++) {
              await move(w, it => potionId(it) === 0, i)
              staged.add(i)
            }
            if (done === 0) await transfer(w, 'blaze_powder', 1, 4)
            for (const ingredient of recipe) {
              if (!find(w, it => it.name === ingredient)) fail('missing_items', `need ${ingredient}`)
              const before = potionId(w.slots[0])
              await transfer(w, ingredient, 1, 3)
              staged.add(3)
              await waitFor(() => Array.from({ length: batch }, (_, i) => potionId(w.slots[i]))
                .every(id => id != null && id !== before), 24)
              staged.delete(3)
            }
            for (let i = 0; i < batch; i++) {
              await guarded(bot.putAway(i))
              staged.delete(i)
              done++
              ex.progress++
            }
          }
        } finally {
          for (const slot of staged) {
            if (bot.currentWindow === w && w.slots[slot]) {
              let timer
              try {
                await Promise.race([bot.putAway(slot), new Promise(resolve => { timer = setTimeout(resolve, 1000) })])
              } catch {} finally { clearTimeout(timer) }
            }
          }
        }
      }, location)
    }
    case 'trade': {
      const target = ex.resolve(a.with)
      const e = bot.entities[target.mob]
      if (!e || e.name !== 'villager') fail('invalid', 'trade needs a villager')
      const index = num(a.offer)
      if (!Number.isInteger(index) || index < 0 || isBaby(bot, e)) fail('no_target_known', 'offer unavailable')
      await ex.approach(target, 2.5)
      if (!bot.entities[e.id]) fail('no_target_known', 'villager is gone')
      const w = await open(bot.openVillager(e))
      try {
        const offer = w.trades[index]
        if (!offer) fail('no_target_known', 'offer unavailable')
        for (let done = 0; done < amount; done++) {
          if (offer.tradeDisabled || offer.nbTradeUses >= offer.maximumNbTradeUses) fail('unreachable', 'trade is out of stock')
          const count = name => w.slots.slice(w.inventoryStart, w.inventoryEnd)
            .reduce((n, it) => n + (it?.name === name ? it.count : 0), 0)
          if (count(offer.inputItem1.name) < offer.realPrice ||
              (offer.hasItem2 && count(offer.inputItem2.name) < offer.inputItem2.count)) fail('missing_items', 'trade cost')
          await guarded(w.trade(index, 1))
          ex.progress++
        }
      } finally { if (bot.currentWindow === w) w.close() }
      return
    }
  }
  fail('invalid', `unknown station action ${verb}`)
}

module.exports = { watchStationRecipes, runStation }
