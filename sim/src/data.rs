//! Static game data (minecraft-data 1.21.11 + hand tables), embedded from data/mc.json.
use rustc_hash::FxHashMap;
use serde::Deserialize;
use std::sync::OnceLock;

pub type BlockId = u16;
pub type ItemId = u16;

#[derive(Deserialize)]
struct RawBlock {
    name: String,
    hardness: f32,
    diggable: bool,
    solid: bool,
    transparent: bool,
    light: u8,
    harvest: Vec<String>,
    tools: FxHashMap<String, f32>,
    drops: Vec<(String, f32, u8, u8)>,
}

#[derive(Deserialize)]
struct RawRecipe {
    out: String,
    n: u16,
    table: bool,
    #[serde(rename = "in")]
    inp: Vec<(String, u16)>,
}

#[derive(Deserialize)]
struct RawItem {
    name: String,
    stack: u16,
    #[serde(default)]
    durability: u32,
    #[serde(default)]
    repair_with: Vec<String>,
}

#[derive(Deserialize)]
struct Raw {
    blocks: Vec<RawBlock>,
    items: Vec<RawItem>,
    recipes: Vec<RawRecipe>,
    smelt: Vec<(String, String, bool, bool)>,
    fuel: Vec<(String, f32)>,
    food: Vec<(String, f32, f32)>,
    weapons: Vec<(String, f32, f32)>,
    armor: Vec<(String, u8, u8)>,
    mobs: Vec<(String, f32, f32, f32, bool, Vec<(String, u8, u8)>)>,
    item_tags: FxHashMap<String, Vec<String>>,
    block_tags: FxHashMap<String, Vec<String>>,
    #[serde(default)]
    farm: Interactions,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Interactions {
    pub crops: FxHashMap<String, (String, u8, String)>,
    pub feed: FxHashMap<String, Vec<String>>,
    pub trades: FxHashMap<String, Vec<(String, u32, String, u32)>>,
    pub brew: FxHashMap<String, Vec<String>>,
    pub enchant: FxHashMap<String, Vec<(String, u32)>>,
    pub stonecut: FxHashMap<String, FxHashMap<String, u32>>,
}

pub struct Drop {
    pub item: ItemId,
    pub p: f32,
    pub lo: u8,
    pub hi: u8,
}

pub struct BlockInfo {
    pub name: String,
    pub hardness: f32,
    pub diggable: bool,
    pub solid: bool,
    pub transparent: bool,
    pub light: u8,
    pub harvest: Vec<ItemId>,
    pub tools: Vec<(ItemId, f32)>,
    pub drops: Vec<Drop>,
    /// item placed to make this block (same name), if any
    pub item: Option<ItemId>,
}

pub struct ItemInfo {
    pub name: String,
    pub stack: u16,
    pub durability: u32,
    pub repair_with: Vec<ItemId>,
    /// block placed by this item (same name), if any
    pub block: Option<BlockId>,
}

pub struct Recipe {
    pub out: ItemId,
    pub n: u16,
    pub table: bool,
    pub inp: Vec<(ItemId, u16)>,
}

pub struct MobInfo {
    pub name: String,
    pub hp: f32,
    pub dmg: f32,
    pub speed: f32,
    pub hostile: bool,
    pub drops: Vec<(ItemId, u8, u8)>,
}

pub struct Data {
    pub blocks: Vec<BlockInfo>,
    pub block_id: FxHashMap<String, BlockId>,
    pub items: Vec<ItemInfo>,
    pub item_id: FxHashMap<String, ItemId>,
    pub recipes: FxHashMap<ItemId, Vec<Recipe>>,
    /// input -> (output, is_food, is_ore)
    pub smelt: FxHashMap<ItemId, (ItemId, bool, bool)>,
    pub fuel: FxHashMap<ItemId, f32>,
    /// food points, saturation
    pub food: FxHashMap<ItemId, (f32, f32)>,
    /// damage, attacks per second
    pub weapon: FxHashMap<ItemId, (f32, f32)>,
    /// slot (0 head .. 3 feet), points
    pub armor: FxHashMap<ItemId, (u8, u8)>,
    pub mobs: Vec<MobInfo>,
    pub mob_id: FxHashMap<String, u8>,
    pub item_tags: FxHashMap<String, Vec<ItemId>>,
    pub block_tags: FxHashMap<String, Vec<BlockId>>,
    pub b: Common,
    pub interactions: Interactions,
}

/// Frequently used block ids.
pub struct Common {
    pub air: BlockId,
    pub cave_air: BlockId,
    pub water: BlockId,
    pub lava: BlockId,
    pub fire: BlockId,
    pub kelp: BlockId,
    pub kelp_plant: BlockId,
    pub seagrass: BlockId,
    pub bedrock: BlockId,
    pub stone: BlockId,
    pub deepslate: BlockId,
    pub dirt: BlockId,
    pub grass_block: BlockId,
    pub sand: BlockId,
    pub sandstone: BlockId,
    pub gravel: BlockId,
    pub snow_block: BlockId,
    pub short_grass: BlockId,
    pub crafting_table: BlockId,
    pub furnace: BlockId,
    pub chest: BlockId,
    pub torch: BlockId,
    pub cactus: BlockId,
    pub dandelion: BlockId,
    pub poppy: BlockId,
}

static DATA: OnceLock<Data> = OnceLock::new();

pub fn data() -> &'static Data {
    DATA.get_or_init(load)
}

fn load() -> Data {
    let raw: Raw = serde_json::from_str(include_str!("../data/mc.json")).expect("mc.json");
    let block_id: FxHashMap<String, BlockId> =
        raw.blocks.iter().enumerate().map(|(i, b)| (b.name.clone(), i as BlockId)).collect();
    let item_id: FxHashMap<String, ItemId> =
        raw.items.iter().enumerate().map(|(i, b)| (b.name.clone(), i as ItemId)).collect();
    let it = |s: &str| -> ItemId { *item_id.get(s).unwrap_or_else(|| panic!("unknown item {s}")) };
    let it_opt = |s: &str| -> Option<ItemId> { item_id.get(s).copied() };

    let blocks: Vec<BlockInfo> = raw
        .blocks
        .iter()
        .map(|b| BlockInfo {
            name: b.name.clone(),
            hardness: b.hardness,
            diggable: b.diggable,
            solid: b.solid,
            transparent: b.transparent,
            light: b.light,
            harvest: {
                let tier = |n: &str| ["wooden", "stone", "copper", "golden", "iron", "diamond", "netherite"].iter().position(|t| n.starts_with(t)).unwrap_or(9);
                let mut h: Vec<&String> = b.harvest.iter().collect();
                h.sort_by_key(|n| tier(n));
                h.into_iter().filter_map(|s| it_opt(s)).collect()
            },
            tools: b.tools.iter().filter_map(|(s, v)| it_opt(s).map(|i| (i, *v))).collect(),
            drops: b
                .drops
                .iter()
                .filter_map(|(s, p, lo, hi)| it_opt(s).map(|item| Drop { item, p: *p, lo: *lo, hi: *hi }))
                .collect(),
            item: it_opt(&b.name),
        })
        .collect();
    let items: Vec<ItemInfo> = raw
        .items
        .iter()
        .map(|i| ItemInfo {
            name: i.name.clone(),
            stack: i.stack.max(1),
            durability: i.durability,
            repair_with: i.repair_with.iter().filter_map(|s| it_opt(s)).collect(),
            block: block_id.get(&i.name).copied(),
        })
        .collect();
    let mut recipes: FxHashMap<ItemId, Vec<Recipe>> = FxHashMap::default();
    for r in &raw.recipes {
        let (Some(out), true) = (it_opt(&r.out), r.inp.iter().all(|(s, _)| it_opt(s).is_some())) else { continue };
        recipes.entry(out).or_default().push(Recipe {
            out,
            n: r.n,
            table: r.table,
            inp: r.inp.iter().map(|(s, c)| (it(s), *c)).collect(),
        });
    }
    // prefer common woods first (oak, then spruce/birch) so "craft stick" uses what most players have
    let wood_rank = |i: &ItemId| -> u32 {
        let n = &raw.items[*i as usize].name;
        let woody = ["planks", "log", "wood", "stem", "hyphae", "slab", "fence"].iter().any(|w| n.contains(w));
        if !woody || n.starts_with("oak_") { 0 } else if n.starts_with("spruce_") || n.starts_with("birch_") { 1 } else { 2 }
    };
    let stone_rank = |i: &ItemId| -> u32 {
        let n = &raw.items[*i as usize].name;
        if n.contains("deepslate") || n.contains("blackstone") { 1 } else { 0 }
    };
    for v in recipes.values_mut() {
        v.sort_by_key(|r| r.inp.iter().map(|(i, _)| wood_rank(i) + stone_rank(i)).sum::<u32>());
    }
    let smelt = raw.smelt.iter().filter_map(|(a, b, f, o)| Some((it_opt(a)?, (it_opt(b)?, *f, *o)))).collect();
    let fuel = raw.fuel.iter().filter_map(|(a, v)| Some((it_opt(a)?, *v))).collect();
    let food = raw.food.iter().filter_map(|(a, p, s)| Some((it_opt(a)?, (*p, *s)))).collect();
    let weapon = raw.weapons.iter().filter_map(|(a, d, s)| Some((it_opt(a)?, (*d, *s)))).collect();
    let armor = raw.armor.iter().filter_map(|(a, s, p)| Some((it_opt(a)?, (*s, *p)))).collect();
    let mut mobs: Vec<MobInfo> = raw
        .mobs
        .iter()
        .map(|(n, hp, dmg, sp, h, drops)| MobInfo {
            name: n.clone(),
            hp: *hp,
            dmg: *dmg,
            speed: *sp,
            hostile: *h,
            drops: drops.iter().filter_map(|(s, lo, hi)| Some((it_opt(s)?, *lo, *hi))).collect(),
        })
        .collect();
    for (n, hp, dmg, sp, h, drops) in crate::endgame::extra_mobs() {
        if !mobs.iter().any(|m| m.name == n) {
            mobs.push(MobInfo {
                name: n.to_string(),
                hp,
                dmg,
                speed: sp,
                hostile: h,
                drops: drops.into_iter().filter_map(|(s, lo, hi)| Some((it_opt(s)?, lo, hi))).collect(),
            });
        }
    }
    let mob_id = mobs.iter().enumerate().map(|(i, m)| (m.name.clone(), i as u8)).collect();
    let item_tags = raw
        .item_tags
        .iter()
        .map(|(k, v)| (k.clone(), v.iter().filter_map(|s| it_opt(s)).collect()))
        .collect();
    let block_tags = raw
        .block_tags
        .iter()
        .map(|(k, v)| (k.clone(), v.iter().filter_map(|s| block_id.get(s).copied()).collect()))
        .collect();
    let bk = |s: &str| -> BlockId { *block_id.get(s).unwrap_or_else(|| panic!("unknown block {s}")) };
    let b = Common {
        air: bk("air"),
        cave_air: bk("cave_air"),
        water: bk("water"),
        lava: bk("lava"),
        fire: bk("fire"),
        kelp: bk("kelp"),
        kelp_plant: bk("kelp_plant"),
        seagrass: bk("seagrass"),
        bedrock: bk("bedrock"),
        stone: bk("stone"),
        deepslate: bk("deepslate"),
        dirt: bk("dirt"),
        grass_block: bk("grass_block"),
        sand: bk("sand"),
        sandstone: bk("sandstone"),
        gravel: bk("gravel"),
        snow_block: bk("snow_block"),
        short_grass: bk("short_grass"),
        crafting_table: bk("crafting_table"),
        furnace: bk("furnace"),
        chest: bk("chest"),
        torch: bk("torch"),
        cactus: bk("cactus"),
        dandelion: bk("dandelion"),
        poppy: bk("poppy"),
    };
    let mut interactions = raw.farm;
    for (potion, steps) in crate::endgame::extra_brew_recipes() {
        interactions
            .brew
            .entry(potion.to_string())
            .or_insert_with(|| steps.into_iter().map(str::to_string).collect());
    }
    Data { blocks, block_id, items, item_id, recipes, smelt, fuel, food, weapon, armor, mobs, mob_id, item_tags, block_tags, b,
        interactions }
}

impl Data {
    #[inline]
    pub fn is_water(&self, b: BlockId) -> bool {
        b == self.b.water || b == self.b.kelp || b == self.b.kelp_plant || b == self.b.seagrass
    }
    pub fn bname(&self, b: BlockId) -> &str {
        &self.blocks[b as usize].name
    }
    pub fn iname(&self, i: ItemId) -> &str {
        &self.items[i as usize].name
    }
    pub fn block(&self, s: &str) -> Option<BlockId> {
        self.block_id.get(s).copied()
    }
    pub fn item(&self, s: &str) -> Option<ItemId> {
        self.item_id.get(s).copied()
    }
    pub fn is_air(&self, b: BlockId) -> bool {
        b == self.b.air || b == self.b.cave_air || self.bname(b) == "void_air"
    }
    pub fn is_liquid(&self, b: BlockId) -> bool {
        b == self.b.water || b == self.b.lava
    }
    /// The player can stand inside this block (air, plants, torches...).
    pub fn passable(&self, b: BlockId) -> bool {
        !self.blocks[b as usize].solid && b != self.b.lava
    }
    /// Seconds to break `b` holding `tool` (None = hand). None if unbreakable.
    pub fn break_time(&self, b: BlockId, tool: Option<ItemId>) -> Option<f32> {
        let info = &self.blocks[b as usize];
        if !info.diggable || info.hardness < 0.0 {
            return None;
        }
        if info.hardness == 0.0 {
            return Some(0.05);
        }
        let speed = tool.and_then(|t| info.tools.iter().find(|(i, _)| *i == t).map(|x| x.1)).unwrap_or(1.0);
        let can = self.can_harvest(b, tool);
        let dmg = speed / info.hardness / if can { 30.0 } else { 100.0 };
        if dmg > 1.0 {
            return Some(0.0);
        }
        Some((1.0 / dmg).ceil() / 20.0 + 0.3) // + 6 ticks of break cooldown
    }
    pub fn can_harvest(&self, b: BlockId, tool: Option<ItemId>) -> bool {
        let h = &self.blocks[b as usize].harvest;
        h.is_empty() || tool.map_or(false, |t| h.contains(&t))
    }
    /// Expand an item name or tag into item ids.
    pub fn items_of(&self, name: &str, is_tag: bool) -> Vec<ItemId> {
        if is_tag {
            self.item_tags.get(name).cloned().unwrap_or_default()
        } else {
            self.item(name).into_iter().collect()
        }
    }
    pub fn blocks_of(&self, name: &str, is_tag: bool) -> Vec<BlockId> {
        if is_tag {
            self.block_tags.get(name).cloned().unwrap_or_default()
        } else {
            self.block(name).into_iter().collect()
        }
    }
    pub fn is_log(&self, b: BlockId) -> bool {
        let n = self.bname(b);
        (n.ends_with("_log") || n.ends_with("_stem")) && !n.starts_with("stripped_")
    }
    pub fn is_leaves(&self, b: BlockId) -> bool {
        self.bname(b).ends_with("_leaves")
    }
    pub fn is_ore(&self, b: BlockId) -> bool {
        let n = self.bname(b);
        n.ends_with("_ore") || n == "ancient_debris"
    }
}
