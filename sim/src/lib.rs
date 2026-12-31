//! M2X simulator v0: event-driven Minecraft-like world for DSL macro-actions.
pub mod actions;
pub mod ast;
pub mod build;
pub mod data;
pub mod endgame;
pub mod gen;
pub mod obs;
pub mod path;
pub mod prof;
pub mod rng;
pub mod sim;
pub mod world;
mod interactions;
#[cfg(feature = "python")]
mod py;

pub use actions::Outcome;
pub use sim::Sim;

use serde_json::{json, Value as J};

fn err_outcome(e: String) -> Outcome {
    Outcome {
        status: "failed".into(),
        cause: Some("invalid".into()),
        res: format!("<res> invalid 0s | {e}"),
        note: e,
        ..Default::default()
    }
}

/// Run one segment given as JSON: either a parse.py AST (`{"seg":...}`) or a parse result (`{"ok":true,"ast":...}`).
pub fn run_value(sim: &mut Sim, v: &J) -> Outcome {
    let v = if v.get("ast").is_some() { &v["ast"] } else { v };
    if v.get("ok") == Some(&J::Bool(false)) {
        return err_outcome(v.get("error").and_then(|x| x.as_str()).unwrap_or("parse error").to_string());
    }
    // meta statements whose arguments are statements / conditions
    if v.get("seg").and_then(|x| x.as_str()) == Some("meta") {
        let st = &v["stmt"];
        let verb = st.get("verb").and_then(|x| x.as_str()).unwrap_or("");
        if verb == "save_routine" {
            let name = st["args"]["name"]["name"].as_str().unwrap_or("").to_string();
            return match ast::routine_body(st) {
                Some(body) => {
                    sim.routines.insert(name, body);
                    Outcome { status: "ok".into(), ..Default::default() }
                }
                None => err_outcome("bad routine body".into()),
            };
        }
        if verb == "milestone" {
            let seg = match ast::segment(v) {
                Ok(s) => s,
                Err(e) => return err_outcome(e),
            };
            let out = sim.run_segment(&seg);
            if let Some(c) = st["args"].get("done_when").and_then(|c| ast::cond(c).ok()) {
                let name = st["args"]["name"]["name"].as_str().unwrap_or("");
                for p in &mut sim.projects {
                    for m in &mut p.milestones {
                        if m.0 == name {
                            m.2 = Some(c.clone());
                        }
                    }
                }
            }
            return out;
        }
    }
    match ast::segment(v) {
        Ok(seg) => {
            let mut out = sim.run_segment(&seg);
            let ev0 = sim.events.len();
            sim.check_milestones();
            out.events.extend(sim.events[ev0..].iter().cloned()); // milestone events reach the stream
            out
        }
        Err(e) => err_outcome(e),
    }
}

pub fn run_json(sim: &mut Sim, s: &str) -> Outcome {
    match serde_json::from_str::<J>(s) {
        Ok(v) => run_value(sim, &v),
        Err(e) => err_outcome(format!("bad json: {e}")),
    }
}

impl Sim {
    /// Mark milestones whose done_when holds; emits <ev> lines.
    pub fn check_milestones(&mut self) {
        let mut done = Vec::new();
        for (pi, p) in self.projects.iter().enumerate() {
            for (mi, m) in p.milestones.iter().enumerate() {
                if !m.3 {
                    if let Some(c) = &m.2 {
                        done.push((pi, mi, c.clone()));
                    }
                }
            }
        }
        for (pi, mi, c) in done {
            let mut k = 0;
            if self.eval(&c, &[], &mut k) {
                self.projects[pi].milestones[mi].3 = true;
                let n = self.projects[pi].milestones[mi].0.clone();
                self.events.push(format!("milestone {n} done"));
            }
        }
    }

    /// Scenario setup (data generation / tests). Returns an error string on bad input.
    pub fn setup(&mut self, v: &J) -> Result<(), String> {
        let d = data::data();
        let cmd = v.get("cmd").and_then(|x| x.as_str()).ok_or("no cmd")?;
        let pos = |k: &str| -> Option<[i32; 3]> {
            let a = v.get(k)?.as_array()?;
            Some([a.first()?.as_i64()? as i32, a.get(1)?.as_i64()? as i32, a.get(2)?.as_i64()? as i32])
        };
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
        let n = |k: &str, def: f64| v.get(k).and_then(|x| x.as_f64()).unwrap_or(def);
        match cmd {
            "give" => {
                let it = d.item(&s("item")).ok_or(format!("unknown item {}", s("item")))?;
                self.give(it, n("n", 1.0) as u32);
            }
            "clear_inv" => {
                self.p.inv.iter_mut().for_each(|x| *x = None);
                self.p.armor = [None; 4];
                self.p.armor_state = Default::default();
                self.p.offhand = None;
                self.p.offhand_state = Default::default();
                self.p.item_state.fill(Default::default());
            }
            "offhand" => {
                let it = d.item(&s("item")).ok_or("unknown item")?;
                self.p.offhand = Some(it);
                self.p.offhand_state = Default::default();
            }
            "effect" => {
                let eff = s("effect");
                if eff.is_empty() {
                    return Err("effect needs effect name".into());
                }
                let dur = n("dur", 180.0).max(0.0) as f32;
                self.apply_effect(&eff, dur);
            }
            "dimension" => {
                let dim = endgame::Dimension::from_name(&s("dim")).ok_or("unknown dimension")?;
                let p = pos("pos").unwrap_or(match dim {
                    endgame::Dimension::Overworld => self.p.spawn,
                    endgame::Dimension::Nether => endgame::overworld_to_nether(self.p.pos),
                    endgame::Dimension::End => [40, 61, 0],
                });
                self.transition_dimension(dim, p);
            }
            "stronghold" => {
                let p = pos("pos").ok_or("stronghold needs pos")?;
                self.stronghold_pos = Some(p);
            }
            "lava_pool" => {
                let p = pos("pos").unwrap_or([self.p.pos[0] + 3, self.p.pos[1] - 1, self.p.pos[2]]);
                self.build_lava_pool(p);
            }
            "structure" => {
                let kind = s("kind");
                match kind.as_str() {
                    "nether_fortress" => {
                        let p = pos("pos").unwrap_or(self.p.pos);
                        self.build_nether_fortress(p);
                    }
                    "stronghold" => {
                        let p = pos("pos").unwrap_or(self.p.pos);
                        let filled = n("filled", 0.0).clamp(0.0, 12.0) as usize;
                        self.build_stronghold_portal_room(p, filled);
                    }
                    "end_island" => {
                        self.build_end_island();
                    }
                    "nether_portal" => {
                        let p = pos("pos").unwrap_or([self.p.pos[0], self.p.pos[1], self.p.pos[2] - 2]);
                        self.build_nether_portal(p);
                    }
                    other => return Err(format!("unknown structure {other}")),
                }
            }
            "armor" => {
                let it = d.item(&s("item")).ok_or("unknown item")?;
                let (slot, _) = d.armor.get(&it).ok_or("not armor")?;
                self.p.armor[*slot as usize] = Some(it);
                self.p.armor_state[*slot as usize] = Default::default();
            }
            "time" => {
                let day = self.t / sim::DAY;
                self.t = day * sim::DAY + n("t", 1000.0) as u64;
            }
            "tp" => {
                let p = pos("pos").ok_or("tp needs pos")?;
                self.p.pos = p;
                self.load_area(2);
            }
            "spawn_point" => self.p.spawn = pos("pos").unwrap_or(self.p.pos),
            "xp" => self.p.xp = interactions::level_points(n("level", 0.0).clamp(0.0, 1000.0) as u32),
            "fire" => self.p.fire = n("seconds", 8.0).max(0.0) as f32,
            "hp" => self.p.hp = n("v", 20.0) as f32,
            "food" => self.p.food = n("v", 20.0) as f32,
            "sat" => self.p.sat = n("v", 5.0) as f32,
            "rain" => self.rain = v.get("on").and_then(|x| x.as_bool()).unwrap_or(true),
            "peaceful" => {
                self.difficulty_peaceful = v.get("on").and_then(|x| x.as_bool()).unwrap_or(true);
                if self.difficulty_peaceful {
                    self.mobs.retain(|m| m.kind == 255 || !d.mobs[m.kind as usize].hostile);
                }
            }
            "spawning" => self.natural_spawn = v.get("on").and_then(|x| x.as_bool()).unwrap_or(true),
            "interrupts" => {
                self.interrupts.hurt = v.get("hurt").and_then(|x| x.as_bool()).unwrap_or(false);
                self.interrupts.hostile = n("hostile", 0.0) as f32;
            }
            "probe" => {
                // wake-head labelling (off by default): see sim::Interrupts
                let i = &mut self.interrupts;
                i.probe = v.get("on").and_then(|x| x.as_bool()).unwrap_or(true);
                i.halt = n("halt", 0.0) as u32;
                i.at = n("at", 0.0) as u64;
                i.after = v.get("after").and_then(|x| x.as_u64()).unwrap_or(0);
            }
            "spawn" => {
                let kind = s("mob");
                let p = match pos("pos") {
                    Some(p) => p,
                    None => {
                        let dist = n("dist", 8.0) as i32;
                        let [x, _, z] = self.p.pos;
                        let (x, z) = (x + dist, z);
                        [x, self.world.ground_y(x, z) + 1, z]
                    }
                };
                let uid = self.uid();
                if kind == "player" {
                    let mut mob = sim::Mob::new(uid, 255, sim::pf(p));
                    mob.name = Some(s("name"));
                    self.mobs.push(mob);
                } else {
                    let k = *d.mob_id.get(&kind).ok_or(format!("unknown mob {kind}"))?;
                    let aggro = v.get("aggro").and_then(|x| x.as_bool()).unwrap_or(false);
                    let mut mob = sim::Mob::new(uid, k, sim::pf(p));
                    mob.aggro = aggro;
                    if kind == "villager" {
                        let profession = v.get("profession").and_then(J::as_str).unwrap_or("farmer");
                        if !d.interactions.trades.contains_key(profession) {
                            return Err(format!("unknown profession {profession}"));
                        }
                        mob.animal.profession = Some(profession.to_owned());
                    }
                    if v.get("baby").and_then(J::as_bool) == Some(true) {
                        mob.animal.adult_at = self.elapsed + 24000;
                    }
                    self.mobs.push(mob);
                }
            }
            "clear_mobs" => self.mobs.retain(|m| m.kind == 255),
            "move_player" => {
                let name = s("name");
                let p = pos("pos").ok_or("move_player needs pos")?;
                if let Some(m) = self.mobs.iter_mut().find(|m| m.kind == 255 && m.name.as_deref() == Some(&name)) {
                    m.pos = sim::pf(p);
                }
            }
            "despawn_player" => {
                let name = s("name");
                self.mobs.retain(|m| !(m.kind == 255 && m.name.as_deref() == Some(&name)));
            }
            "player_hp" => {
                let name = s("name");
                let hp = n("hp", 20.0) as f32;
                if let Some(m) = self.mobs.iter_mut().find(|m| m.kind == 255 && m.name.as_deref() == Some(&name)) {
                    m.hp = hp.clamp(1.0, 20.0);
                }
            }
            "chest_add" => {
                let p = pos("pos").ok_or("chest_add needs pos")?;
                let id = d.item(&s("item")).ok_or(format!("unknown item {}", s("item")))?;
                let delta = n("n", 1.0) as i32;
                if let Some(inv) = self.chest_inv.get_mut(&p) {
                    if delta > 0 {
                        let mut rem = delta as u16;
                        for (it, c, state) in inv.iter_mut() {
                            if *it == id && *c < 64 && *state == Default::default() {
                                let add = rem.min(64 - *c);
                                *c += add;
                                rem -= add;
                                if rem == 0 {
                                    break;
                                }
                            }
                        }
                        while rem > 0 && inv.len() < 27 {
                            let add = rem.min(64);
                            inv.push((id, add, Default::default()));
                            rem -= add;
                        }
                    } else if delta < 0 {
                        let mut rem = (-delta) as u16;
                        for (it, c, _) in inv.iter_mut() {
                            if *it == id && rem > 0 {
                                let take = rem.min(*c);
                                *c -= take;
                                rem -= take;
                            }
                        }
                        inv.retain(|(_, c, _)| *c > 0);
                    }
                }
            }
            "fill" => {
                let (a, b) = (pos("from").ok_or("fill needs from")?, pos("to").ok_or("fill needs to")?);
                let blk = d.block(&s("block")).ok_or(format!("unknown block {}", s("block")))?;
                let (lo, hi) = ([a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])], [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]);
                if (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1) > 200_000 {
                    return Err("fill too large".into());
                }
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        for x in lo[0]..=hi[0] {
                            self.world.set(x, y, z, blk);
                        }
                    }
                }
            }
            "setblock" => {
                let p = pos("pos").ok_or("setblock needs pos")?;
                let b = d.block(&s("block")).ok_or(format!("unknown block {}", s("block")))?;
                self.set_plant_block(p, b);
                if let Some(age) = v.get("age").and_then(J::as_u64) {
                    self.set_crop_age(p, age.min(255) as u8)?;
                }
                if b == d.b.chest && !self.chests.contains(&p) {
                    self.chests.push(p);
                    self.chest_inv.entry(p).or_default();
                }
            }
            "chest" => {
                let p = pos("pos").ok_or("chest needs pos")?;
                self.world.set(p[0], p[1], p[2], d.b.chest);
                let mut inv = Vec::new();
                for it in v.get("items").and_then(|x| x.as_array()).cloned().unwrap_or_default() {
                    let name = it.get(0).and_then(|x| x.as_str()).unwrap_or("");
                    let k = it.get(1).and_then(|x| x.as_u64()).unwrap_or(1) as u16;
                    inv.push((d.item(name).ok_or(format!("unknown item {name}"))?, k, Default::default()));
                }
                if !self.chests.contains(&p) {
                    self.chests.push(p);
                }
                self.chest_inv.insert(p, inv);
            }
            "mark" => {
                let p = pos("pos").unwrap_or(self.p.pos);
                self.places.push((s("name"), p));
            }
            "clear_events" => {
                self.events.clear();
                self.chat.clear();
            }
            c => return Err(format!("unknown setup cmd {c}")),
        }
        Ok(())
    }

    pub fn state_json(&mut self) -> J {
        let d = data::data();
        let mut inv = serde_json::Map::new();
        for (i, n) in self.p.inv.iter().flatten() {
            let e = inv.entry(d.iname(*i).to_string()).or_insert(json!(0));
            *e = json!(e.as_u64().unwrap_or(0) + *n as u64);
        }
        let hostile = self.hostile_dist();
        let night = self.is_night();
        let mut stored = serde_json::Map::new();
        for c in &self.chests {
            for (i, n, _) in self.chest_inv.get(c).into_iter().flatten() {
                let e = stored.entry(d.iname(*i).to_string()).or_insert(json!(0));
                *e = json!(e.as_u64().unwrap_or(0) + *n as u64);
            }
        }
        let placed_alive = self.placed.iter().filter(|q| !d.is_air(self.world.get(q[0], q[1], q[2]))).count();
        let light = self.light();
        let mut effects = serde_json::Map::new();
        for (k, v) in &self.p.effects {
            effects.insert(k.clone(), json!((*v * 10.0).round() / 10.0));
        }
        json!({
            "pos": self.p.pos,
            "dimension": self.dim.name(),
            "hp": self.p.hp,
            "food": self.p.food,
            "sat": self.p.sat,
            "xp": self.p.xp,
            "level": self.xp_level(),
            "fire": self.p.fire.max(0.0),
            "effects": effects,
            "dragon_defeated": self.dragon_defeated,
            "item_traits": self.p.item_state.iter().enumerate().filter_map(|(slot, state)| {
                let (id, _) = self.p.inv[slot]?;
                (state.damage > 0 || !state.enchantments.is_empty() || state.potion.is_some()).then(||
                    json!({"slot": slot, "item": d.iname(id), "damage": state.damage,
                        "enchantments": state.enchantments, "potion": state.potion}))
            }).collect::<Vec<_>>(),
            "t": self.t,
            "day": self.t / sim::DAY + 1,
            "tod": self.tod(),
            "night": night,
            "light": light,
            "inv": inv,
            "armor": self.p.armor.iter().map(|a| a.map(|i| d.iname(i).to_string())).collect::<Vec<_>>(),
            "held": self.held_item().map(|i| d.iname(i).to_string()),
            "offhand": self.p.offhand.map(|i| d.iname(i).to_string()),
            "hostile": hostile,
            "mobs": self.mobs.len(),
            "chests": self.chests.len(),
            "stored": stored,
            "placed": placed_alive,
            "places": self.places.iter().map(|(n, p)| json!([n, p])).collect::<Vec<_>>(),
            "columns": self.world.loaded_columns(),
            "stats": self.stats,
            "chat": self.chat,
        })
    }
}
