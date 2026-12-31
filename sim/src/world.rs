//! Voxel world: lazily generated 16x256x16 columns of copy-on-write paletted sections.
//! Cloning a World is cheap (Arc per section), so snapshots / branching replays cost ~nothing.
use crate::data::{data, BlockId};
use crate::endgame::Dimension;
use crate::gen;
use rustc_hash::FxHashMap;
use std::sync::Arc;

pub const YMIN: i32 = -64;
pub const YMAX: i32 = 192; // exclusive
pub const NSEC: usize = ((YMAX - YMIN) / 16) as usize;

#[derive(Clone)]
pub enum Section {
    Uniform(BlockId),
    Pal { pal: Vec<BlockId>, idx: Box<[u8; 4096]> },
    Full(Box<[BlockId; 4096]>),
}

impl Section {
    #[inline]
    pub fn get(&self, i: usize) -> BlockId {
        match self {
            Section::Uniform(b) => *b,
            Section::Pal { pal, idx } => pal[idx[i] as usize],
            Section::Full(a) => a[i],
        }
    }
    pub fn set(&mut self, i: usize, b: BlockId) {
        match self {
            Section::Uniform(u) => {
                if *u == b {
                    return;
                }
                let mut idx = Box::new([0u8; 4096]);
                idx[i] = 1;
                *self = Section::Pal { pal: vec![*u, b], idx };
            }
            Section::Pal { pal, idx } => {
                let k = match pal.iter().position(|&p| p == b) {
                    Some(k) => k,
                    None if pal.len() < 256 => {
                        pal.push(b);
                        pal.len() - 1
                    }
                    None => {
                        let mut a = Box::new([0u16; 4096]);
                        for j in 0..4096 {
                            a[j] = pal[idx[j] as usize];
                        }
                        a[i] = b;
                        *self = Section::Full(a);
                        return;
                    }
                };
                idx[i] = k as u8;
            }
            Section::Full(a) => a[i] = b,
        }
    }
}

#[derive(Clone)]
pub struct Column {
    pub secs: Vec<Arc<Section>>,
    pub biome: Vec<u8>, // 16x16, index z*16+x
}

#[derive(Clone)]
pub struct World {
    pub seed: u64,
    pub dim: Dimension,
    pub cols: FxHashMap<(i32, i32), Arc<Column>>,
    /// passive mobs created by terrain generation, drained by the Sim
    pub spawns: Vec<(u8, [i32; 3])>,
    /// last column read by `get` (pathfinding reads the same column many times in a row). Holds an extra Arc
    /// reference, so `set` drops it before `Arc::make_mut` (otherwise the column would be copied).
    last: Option<((i32, i32), Arc<Column>)>,
}

#[inline]
fn sidx(x: i32, y: i32, z: i32) -> usize {
    (((y & 15) << 8) | ((z & 15) << 4) | (x & 15)) as usize
}

impl World {
    pub fn new(seed: u64) -> Self {
        Self::new_in(seed, Dimension::Overworld)
    }

    pub fn new_in(seed: u64, dim: Dimension) -> Self {
        World { seed, dim, cols: FxHashMap::default(), spawns: Vec::new(), last: None }
    }

    #[inline]
    pub(crate) fn col(&mut self, cx: i32, cz: i32) -> &Arc<Column> {
        let seed = self.seed;
        let dim = self.dim;
        self.cols.entry((cx, cz)).or_insert_with(|| {
            let (column, spawns) = match dim {
                Dimension::Overworld => gen::gen_column(seed, cx, cz),
                Dimension::Nether => crate::endgame::gen_nether_column(seed, cx, cz),
                Dimension::End => crate::endgame::gen_end_column(seed, cx, cz),
            };
            self.spawns.extend(spawns);
            Arc::new(column)
        })
    }

    #[inline]
    pub fn get(&mut self, x: i32, y: i32, z: i32) -> BlockId {
        if y < YMIN {
            return if self.dim == Dimension::End { data().b.air } else { data().b.bedrock };
        }
        if y >= YMAX {
            return data().b.air;
        }
        let key = (x >> 4, z >> 4);
        if let Some((k, c)) = &self.last {
            if *k == key {
                return c.secs[((y - YMIN) >> 4) as usize].get(sidx(x, y, z));
            }
        }
        let c = self.col(key.0, key.1).clone();
        let b = c.secs[((y - YMIN) >> 4) as usize].get(sidx(x, y, z));
        self.last = Some((key, c));
        b
    }

    pub fn set(&mut self, x: i32, y: i32, z: i32, b: BlockId) {
        if !(YMIN..YMAX).contains(&y) {
            return;
        }
        self.last = None;
        self.col(x >> 4, z >> 4);
        let c = Arc::make_mut(self.cols.get_mut(&(x >> 4, z >> 4)).unwrap());
        Arc::make_mut(&mut c.secs[((y - YMIN) >> 4) as usize]).set(sidx(x, y, z), b);
    }

    pub fn biome(&mut self, x: i32, z: i32) -> u8 {
        let c = self.col(x >> 4, z >> 4);
        c.biome[((z & 15) * 16 + (x & 15)) as usize]
    }

    /// y of the highest solid non-leaf block (ground), or YMIN.
    pub fn ground_y(&mut self, x: i32, z: i32) -> i32 {
        let d = data();
        let column = self.col(x >> 4, z >> 4);
        let ground = |b| (d.blocks[b as usize].solid && !d.is_leaves(b)) || d.is_liquid(b);
        for (sy, section) in column.secs.iter().enumerate().rev() {
            let base = YMIN + sy as i32 * 16;
            if let Section::Uniform(b) = **section {
                if ground(b) { return base + 15; }
                continue;
            }
            for y in (base..base + 16).rev() {
                if ground(section.get(sidx(x, y, z))) { return y; }
            }
        }
        YMIN
    }

    /// Nothing opaque between (x,y,z) and the sky.
    pub fn sky(&mut self, x: i32, y: i32, z: i32) -> bool {
        if y >= YMAX - 1 { return true; }
        if y < YMIN - 1 { return false; }
        let d = data();
        let first = ((y + 1 - YMIN) >> 4) as usize;
        let column = self.col(x >> 4, z >> 4);
        let opaque = |b| !d.blocks[b as usize].transparent && !d.is_air(b);
        for (sy, section) in column.secs.iter().enumerate().skip(first) {
            if let Section::Uniform(b) = **section {
                if opaque(b) { return false; }
                continue;
            }
            let base = YMIN + sy as i32 * 16;
            for yy in (y + 1).max(base)..base + 16 {
                if opaque(section.get(sidx(x, yy, z))) { return false; }
            }
        }
        true
    }

    /// Feet block (x,y,z) is a place a player can stand.
    #[inline]
    pub fn standable(&mut self, x: i32, y: i32, z: i32) -> bool {
        let d = data();
        let below = self.get(x, y - 1, z);
        let feet = self.get(x, y, z);
        let head = self.get(x, y + 1, z);
        (d.blocks[below as usize].solid || d.is_water(below))
            && d.passable(feet)
            && d.passable(head)
            && below != d.b.cactus
    }

    pub fn loaded_columns(&self) -> usize {
        self.cols.len()
    }
}
