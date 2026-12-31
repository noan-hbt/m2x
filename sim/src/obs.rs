//! The <obs> sheet (spec §6) and <d> deltas.
use crate::data::{data, BlockId};
use crate::endgame::Dimension;
use crate::path::P;
use crate::sim::{bdist, pf, Sim, DAY, INV};

fn interest(b: BlockId) -> Option<(i32, &'static str)> {
    let d = data();
    let n = d.bname(b);
    let base = n.trim_start_matches("deepslate_");
    Some(match base {
        "wheat" | "carrots" | "potatoes" | "beetroots" => (95, "crop"),
        "diamond_ore" | "emerald_ore" | "ancient_debris" => (100, "ore"),
        "nether_portal" | "end_portal" | "end_portal_frame" => (95, "portal"),
        "chest" | "barrel" => (90, "store"),
        "crafting_table" | "furnace" | "blast_furnace" | "smoker" | "stonecutter" | "smithing_table"
        | "enchanting_table" | "anvil" | "chipped_anvil" | "damaged_anvil" | "brewing_stand" => (85, "station"),
        "obsidian" | "crying_obsidian" | "spawner" | "nether_wart" => (78, "resource"),
        "sugar_cane" | "sweet_berry_bush" | "clay" | "pumpkin" | "melon" | "brown_mushroom" | "red_mushroom"
        | "cactus" | "dead_bush" | "kelp" | "seagrass" => (65, "resource"),
        "nether_quartz_ore" | "nether_gold_ore" => (65, "ore"),
        "short_grass" | "tall_grass" | "dandelion" | "poppy" | "cornflower" | "oxeye_daisy"
        | "azure_bluet" | "allium" | "red_tulip" | "orange_tulip" | "white_tulip" | "pink_tulip"
        | "lily_of_the_valley" => (48, "resource"),
        "gold_ore" => (80, "ore"),
        "lava" => (75, "liquid"),
        "iron_ore" => (70, "ore"),
        "redstone_ore" | "lapis_ore" => (50, "ore"),
        "coal_ore" => (45, "ore"),
        "copper_ore" => (40, "ore"),
        "water" => (30, "liquid"),
        // placed / valuable blocks a player notices (bench tasks: "go to the gold block", "break the glass")
        "gold_block" | "iron_block" | "diamond_block" | "emerald_block" | "lapis_block" | "redstone_block" => (55, "block"),
        "glass" | "glass_pane" => (20, "block"),
        _ if n.ends_with("_bed") => (80, "station"),
        _ if d.is_log(b) && !n.ends_with("_stem") => (60, "tree"),
        _ => return None,
    })
}

impl Sim {
    fn interesting_ids() -> &'static Vec<BlockId> {
        use std::sync::OnceLock;
        static IDS: OnceLock<Vec<BlockId>> = OnceLock::new();
        IDS.get_or_init(|| (0..data().blocks.len() as BlockId).filter(|b| interest(*b).is_some()).collect())
    }

    /// Visible blocks (grouped) and entities around: (block rows, entity rows); also renumbers refs.
    pub fn obs_lists(&mut self, r: i32, max_blocks: usize) -> Vec<String> {
        let (b, e) = self.scan_refs(r, max_blocks);
        b.into_iter().chain(e).collect()
    }

    fn scan_refs(&mut self, r: i32, max_blocks: usize) -> (Vec<String>, Vec<String>) {
        let d = data();
        let me = self.p.pos;
        let found = self.find_blocks(me, Self::interesting_ids(), r, 600);
        let mut used = rustc_hash::FxHashSet::default();
        let mut groups: Vec<(i32, f32, P, BlockId, usize, &'static str)> = Vec::new();
        let mut per_kind: rustc_hash::FxHashMap<BlockId, usize> = Default::default();
        for p in &found {
            if used.contains(p) {
                continue;
            }
            let b = self.world.get(p[0], p[1], p[2]);
            let Some((score, kind)) = interest(b) else { continue };
            // flood the vein / trunk (same block, 6-neighbours) among found blocks
            let mut stack = vec![*p];
            let mut members = vec![];
            used.insert(*p);
            while let Some(q) = stack.pop() {
                members.push(q);
                if members.len() > 64 {
                    break;
                }
                if kind == "crop" { break; }
                for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                    let n = [q[0] + dx, q[1] + dy, q[2] + dz];
                    if !used.contains(&n) && self.world.get(n[0], n[1], n[2]) == b {
                        if kind == "tree" && dy == 0 {
                            continue;
                        }
                        used.insert(n);
                        stack.push(n);
                    }
                }
            }
            let k = per_kind.entry(b).or_insert(0);
            *k += 1;
            let cap = match kind {
                "liquid" | "resource" => 1,
                "tree" => 3,
                _ => 3,
            };
            if *k > cap {
                continue;
            }
            // representative: the nearest member (lowest log for trees)
            let rep = if kind == "tree" {
                *members.iter().min_by_key(|q| q[1]).unwrap()
            } else {
                *members.iter().min_by(|a, b| bdist(**a, me).partial_cmp(&bdist(**b, me)).unwrap()).unwrap()
            };
            if b == d.b.chest && !self.chests.contains(&rep) {
                self.chests.push(rep);
                self.chest_inv.entry(rep).or_default();
            }
            let size = if kind == "liquid" { 1 } else { members.len() };
            groups.push((score, bdist(rep, me), rep, b, size, kind));
        }
        groups.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.partial_cmp(&b.1).unwrap()));
        groups.truncate(max_blocks);
        self.obs_blocks.clear();
        let mut rows = Vec::new();
        for (i, (_, _, p, b, n, kind)) in groups.iter().enumerate() {
            self.obs_blocks.push((*p, *b));
            let extra = if let Some((age, max)) = self.crop_age(*p, *b) { format!(" age {age}/{max}") }
                else if *kind == "tree" { " tree".to_string() } else if *n > 1 { format!(" x{n}") } else { String::new() };
            rows.push(format!("$b{i} {} {} ({},{},{}){extra}", d.bname(*b), self.dist_dir(pf(*p)), p[0], p[1], p[2]));
        }
        // entities
        let pp = pf(me);
        let mut ents: Vec<(f32, u32)> = self
            .mobs
            .iter()
            .filter_map(|m| {
                let dist = ((m.pos[0] - pp[0]).powi(2) + (m.pos[1] - pp[1]).powi(2) + (m.pos[2] - pp[2]).powi(2)).sqrt();
                let cap = if m.kind != 255
                    && matches!(d.mobs[m.kind as usize].name.as_str(), "ender_dragon" | "end_crystal" | "ghast")
                {
                    64.0
                } else {
                    32.0
                };
                (dist <= cap).then_some((dist, m.uid))
            })
            .chain(self.drops.iter().map(|x| (bdist(x.pos, me), x.uid)).filter(|x| x.0 <= 16.0))
            .collect();
        ents.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        ents.truncate(12);
        self.obs_ents = ents.iter().map(|x| Some(x.1)).collect();
        let erows = ents.iter().enumerate().map(|(i, (_, uid))| format!("$e{i} {}", self.ent_text(*uid))).collect();
        (rows, erows)
    }

    fn ent_text(&self, uid: u32) -> String {
        let d = data();
        if let Some(m) = self.mob_by_uid(uid) {
            if m.kind == 255 {
                return format!("player {} {}", m.name.as_deref().unwrap_or("?"), self.dist_dir(m.pos));
            }
            let info = &d.mobs[m.kind as usize];
            let mut s = format!("{} {}", info.name, self.dist_dir(m.pos));
            if d.interactions.feed.contains_key(&info.name) || info.name == "villager" {
                s += if m.animal.adult_at > self.elapsed { " baby" } else { " adult" };
            }
            if info.name == "sheep" { s += if m.animal.sheared { " shorn" } else { " woolly" }; }
            if info.name == "wolf" { s += if m.animal.tamed { " tamed" } else { " wild" }; }
            if m.animal.leashed { s += " leashed"; }
            if let Some(profession) = &m.animal.profession {
                s += &format!(" {profession}");
            }
            if info.hostile || m.hp < info.hp {
                s += &format!(" hp {}", m.hp.ceil());
            }
            if info.name == "creeper" && m.fuse > 0.0 {
                s += " hissing";
            }
            if info.name == "ender_dragon" {
                s += if m.phase == 1 { " perching" } else { " circling" };
            }
            return s;
        }
        if let Some(x) = self.drops.iter().find(|x| x.uid == uid) {
            return format!("item {} x{} {}", d.iname(x.item), x.n, self.dist_dir(pf(x.pos)));
        }
        "gone".into()
    }

    /// Full <obs> sheet. Renumbers $b / $e / $c references.
    pub fn obs(&mut self) -> String {
        crate::prof!("obs");
        let d = data();
        self.adopt_spawns();
        let [x, y, z] = self.p.pos;
        let day = self.t / DAY + 1;
        let tod = self.tod();
        let hh = (tod / 1000 + 6) % 24;
        let mm = (tod % 1000) * 60 / 1000;
        let biome = self.dim.biome_name(self.world.biome(x, z));
        let sky = self.world.sky(x, y, z);
        let light = self.light();
        let mut out = vec!["<obs>".to_string()];
        let dim_suffix = if self.dim == Dimension::Overworld {
            String::new()
        } else {
            format!(" ; dim {}", self.dim.name())
        };
        out.push(format!(
            "t {day}d {hh:02}:{mm:02} {}{} ; pos ({x},{y},{z}) {biome} {} ; light {light}{dim_suffix}",
            if self.is_night() { "night" } else { "day" },
            if self.rain { " rain" } else { "" },
            if sky { "sky" } else { "no-sky" }
        ));
        let air = if self.p.air >= 300.0 { "ok".to_string() } else { format!("{}/20", (self.p.air / 15.0).round()) };
        let worn: Vec<&str> = self.p.armor.iter().map(|a| a.map_or("-", |i| d.iname(i))).collect();
        let offhand_s = self
            .p
            .offhand
            .map(|i| format!(" ; offhand {}", d.iname(i)))
            .unwrap_or_default();
        let fx_s = if self.p.effects.is_empty() {
            String::new()
        } else {
            let mut fx: Vec<(&String, &f32)> = self.p.effects.iter().collect();
            fx.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> = fx.into_iter().map(|(k, v)| format!("{k} {}s", v.ceil() as i32)).collect();
            format!(" ; fx {}", parts.join(", "))
        };
        out.push(format!(
            "body hp {}/20 food {}/20 sat {} armor {} air {air}{} ; held {} ; worn {}{offhand_s}{fx_s}",
            self.p.hp.ceil(),
            self.p.food,
            self.p.sat.floor(),
            self.armor_points() as i32,
            if self.p.fire > 0.0 { " burning" } else { "" },
            self.held_item().map_or("-", |i| d.iname(i)),
            worn.join("/")
        ));
        let mut inv: Vec<(u16, u32)> = Vec::new();
        for (i, n) in self.p.inv.iter().flatten() {
            match inv.iter_mut().find(|x| x.0 == *i) {
                Some(e) => e.1 += *n as u32,
                None => inv.push((*i, *n as u32)),
            }
        }
        let inv_s: Vec<String> = inv.iter().map(|(i, n)| format!("{} {n}", d.iname(*i))).collect();
        let mut inventory = format!(
            "inv {} ; free {}/{INV}",
            if inv_s.is_empty() { "-".to_string() } else { inv_s.join(", ") },
            self.free_slots()
        );
        if self.p.xp > 0 {
            inventory.push_str(&format!(" ; xp {} level {}", self.p.xp, self.xp_level()));
        }
        for (item, state) in self.p.inv.iter().map(|slot| slot.map(|(id, _)| id)).zip(&self.p.item_state)
            .chain(self.p.armor.iter().copied().zip(&self.p.armor_state)) {
            let Some(item) = item else { continue; };
            for (enchant, level) in &state.enchantments {
                inventory.push_str(&format!(" ; {} {enchant} {level}", d.iname(item)));
            }
            if let Some(potion) = &state.potion {
                inventory.push_str(&format!(" ; {} {potion}", d.iname(item)));
            }
        }
        out.push(inventory);
        let (brows, erows) = self.scan_refs(16, 16);
        out.push("blocks".into());
        out.extend(brows);
        out.push("entities".into());
        out.extend(erows);
        out.push("chests".into());
        let me = self.p.pos;
        for (i, c) in self.chests.clone().iter().enumerate() {
            let label = self.place_label(*c).map(|l| format!("{l} ")).unwrap_or_default();
            let inv = self.chest_inv.get(c).cloned().unwrap_or_default();
            let mut agg: Vec<(u16, u32)> = Vec::new();
            for (it, n, _) in &inv {
                match agg.iter_mut().find(|x| x.0 == *it) {
                    Some(e) => e.1 += *n as u32,
                    None => agg.push((*it, *n as u32)),
                }
            }
            agg.sort_by(|a, b| b.1.cmp(&a.1));
            let summary: Vec<String> = agg.iter().take(3).map(|(it, n)| format!("{} {n}", d.iname(*it))).collect();
            out.push(format!(
                "$c{i} {label}{}m \"{}\" {}/27",
                bdist(*c, me).round(),
                if summary.is_empty() { "empty".to_string() } else { summary.join(", ") },
                inv.len()
            ));
        }
        if let Some(f) = self.focus {
            let p = &self.projects[f];
            let next = p.milestones.iter().find(|m| !m.3).map(|m| format!(" ; next milestone {}", m.0)).unwrap_or_default();
            out.push(format!("goal {} : {}{next}", p.name, p.goal));
        }
        out.push("</obs>".into());
        self.obs_night = self.is_night();
        self.obs_hp = self.p.hp.ceil();
        out.join("\n")
    }

    /// <d> line describing what changed since the last <obs>/<d>, keeping existing refs stable.
    pub fn delta(&mut self) -> Option<String> {
        self.delta_ex(false)
    }

    /// `mid` (probe mode, during an action): HP only reported when it drops, and an observed hostile getting
    /// closer (16/8/4 m) is reported again (`$e3 zombie 6m NW hp 20`).
    pub fn delta_ex(&mut self, mid: bool) -> Option<String> {
        let me = self.p.pos;
        let pp = pf(me);
        let mut parts = Vec::new();
        // disappeared
        for i in 0..self.obs_ents.len() {
            if let Some(uid) = self.obs_ents[i] {
                let alive = self.mob_by_uid(uid).map_or(false, |m| {
                    ((m.pos[0] - pp[0]).powi(2) + (m.pos[1] - pp[1]).powi(2) + (m.pos[2] - pp[2]).powi(2)).sqrt() <= 40.0
                }) || self.drops.iter().any(|x| x.uid == uid);
                if !alive {
                    self.obs_ents[i] = None;
                    parts.push(format!("-$e{i}"));
                }
            }
        }
        // new hostiles / players within 24
        let known: Vec<u32> = self.obs_ents.iter().flatten().copied().collect();
        let mut new: Vec<(f32, u32)> = self
            .mobs
            .iter()
            .filter(|m| !known.contains(&m.uid))
            .map(|m| (((m.pos[0] - pp[0]).powi(2) + (m.pos[1] - pp[1]).powi(2) + (m.pos[2] - pp[2]).powi(2)).sqrt(), m.uid))
            .filter(|x| x.0 <= 24.0)
            .collect();
        new.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (_, uid) in new.into_iter().take(4) {
            if self.obs_ents.len() >= 32 {
                break;
            }
            let i = self.obs_ents.len();
            self.obs_ents.push(Some(uid));
            parts.push(format!("+$e{i} {}", self.ent_text(uid)));
            if let Some(b) = self.hostile_bucket(uid, pp) {
                self.obs_hb.insert(uid, b);
            }
        }
        if mid {
            for i in 0..self.obs_ents.len() {
                let Some(uid) = self.obs_ents[i] else { continue };
                let Some(b) = self.hostile_bucket(uid, pp) else { continue };
                let old = self.obs_hb.get(&uid).copied().unwrap_or(0);
                if b > old {
                    parts.push(format!("$e{i} {}", self.ent_text(uid)));
                    self.obs_hb.insert(uid, b);
                } else if b + 1 < old {
                    self.obs_hb.insert(uid, b); // moved well away: a new approach is reported again
                }
            }
        }
        let night = self.is_night();
        if night != self.obs_night {
            parts.push(if night { "night".into() } else { "day".into() });
            self.obs_night = night;
        }
        let hp = self.p.hp.ceil();
        if (hp - self.obs_hp).abs() >= 1.0 && (!mid || hp < self.obs_hp) {
            parts.push(format!("hp {hp}"));
            self.obs_hp = hp;
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("<d> {}", parts.join(" ; ")))
        }
    }

    /// Distance bucket of a live hostile mob (None for other entities).
    fn hostile_bucket(&self, uid: u32, pp: [f32; 3]) -> Option<u8> {
        let m = self.mob_by_uid(uid)?;
        if m.kind == 255 || !data().mobs[m.kind as usize].hostile {
            return None;
        }
        let d = ((m.pos[0] - pp[0]).powi(2) + (m.pos[1] - pp[1]).powi(2) + (m.pos[2] - pp[2]).powi(2)).sqrt();
        Some(if d <= 4.0 { 3 } else if d <= 8.0 { 2 } else if d <= 16.0 { 1 } else { 0 })
    }
}
