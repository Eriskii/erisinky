//! Weight image and expert pool for GPUs that have their own memory (CUDA, ROCm).
//!
//! On Apple Silicon the whole GGUF file (16.3 GiB for Q4_K_M) is one zero-copy buffer. A 12 GB or
//! 16 GB card cannot hold that. Inkling 2 Mini is a mixture of experts: about 94% of the bytes are
//! the 128 experts of each of the 24 layers, and one token uses 8 experts per layer. So:
//!
//!   * the dense weights (embedding, attention, output head: about 1 GiB) are always on the GPU;
//!   * the experts live in a pool with a byte budget. A unit is one (layer, expert): its gate/up
//!     tensor and its down tensor together;
//!   * the kernels find an expert through a table in the image header (`INK_XW` in
//!     `rt/ink_rt.h`). A kernel that needs an expert that is not in the pool reports a fault; the
//!     host loads the unit (it evicts units that were not used recently) and the backend runs the
//!     launches again from the one that faulted.
//!
//! Image layout (offsets from the start of the buffer bound as `W`):
//!   [0, HDR)            header: tables XTAB and XUSE (see ink_rt.h)
//!   [HDR, dense_end)    every tensor that is not an expert tensor
//!   [dense_end, ...)    a region that is always valid to read, then the pool slots
//!
//! The layout is the same on every backend, so the CPU emulator can run it too (`INK_WIMAGE=1`).

use super::{Buf, Gpu, RawMem};
use crate::gguf::Gguf;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

pub const XTAG: u64 = 1 << 63;
pub const XROWS: usize = 64;
/// table stride: slots per tensor row in XTAB / XUSE (a model has at most this many experts per layer)
const NE: usize = 128;
const HDR: usize = 256 << 10;
const XTAB_OFF: usize = 4096;
const XUSE_OFF: usize = XTAB_OFF + XROWS * NE * 4;
const PAD: usize = 4096;

fn al(x: usize, a: usize) -> usize { x.div_ceil(a) * a }

/// One expert tensor (table row): `[rows..., 128 experts]` in the file at `foff`, `ebytes` per expert.
#[derive(Clone, Copy, Debug)]
pub struct XTensor { pub foff: u64, pub ebytes: usize }

/// Layout of the image, computed from the GGUF before any GPU memory is allocated.
pub struct XPlan {
    /// (file offset, bytes, image offset) of the dense tensors, sorted by file offset
    dense: Vec<(u64, u64, u64)>,
    pub dense_end: usize,
    /// expert tensors by table row: row 2 * layer = gate/up, row 2 * layer + 1 = down
    pub xt: Vec<XTensor>,
    /// experts per layer of this model (128, or fewer in a pruned model)
    pub nexp: usize,
}

impl XPlan {
    /// `experts`: per layer, the names of its gate/up and its down expert tensors.
    pub fn new(g: &Gguf, experts: &[(String, String)]) -> XPlan {
        assert!(experts.len() * 2 <= XROWS);
        let mut xt = Vec::new();
        let mut xnames = std::collections::HashSet::new();
        let nexp = *g.tensor(&experts[0].0).ne.last().unwrap() as usize;
        assert!(nexp >= 1 && nexp <= NE, "{nexp} experts per layer: at most {NE} are supported");
        for (gu, dn) in experts {
            for n in [gu, dn] {
                let t = g.tensor(n);
                assert_eq!(*t.ne.last().unwrap() as usize, nexp, "{n}: expected {nexp} experts");
                xt.push(XTensor { foff: t.file_off, ebytes: (t.nbytes / nexp as u64) as usize });
                xnames.insert(n.clone());
            }
        }
        let mut ts: Vec<_> = g.tensors.values().filter(|t| !xnames.contains(&t.name)).collect();
        ts.sort_by_key(|t| t.file_off);
        let mut off = HDR;
        let mut dense = Vec::new();
        for t in ts {
            // keep the low bits of the file offset (kernels load 16-byte vectors from weight rows)
            let o = al(off, 256) + (t.file_off as usize & 255);
            dense.push((t.file_off, t.nbytes, o as u64));
            off = o + t.nbytes as usize + PAD;       // kernels may read a little past the end of a row
        }
        XPlan { dense, dense_end: al(off, 4096), xt, nexp }
    }

    /// Offset that the kernels use for the tensor at file offset `foff`: an image offset for a dense tensor, a tagged
    /// table row for an expert tensor.
    pub fn map(&self, foff: u64) -> u64 {
        if let Some(r) = self.xt.iter().position(|t| t.foff == foff) { return XTAG | ((r as u64) << 32); }
        let i = self.dense.partition_point(|d| d.0 <= foff);
        assert!(i > 0, "file offset {foff} is not in a tensor");
        let (f, n, o) = self.dense[i - 1];
        assert!(foff < f + n, "file offset {foff} is not in a dense tensor");
        o + (foff - f)
    }

    /// bytes of one pool unit of `layer`
    pub fn unit_bytes(&self, layer: usize) -> usize { al(self.xt[2 * layer].ebytes + PAD, 256) + al(self.xt[2 * layer + 1].ebytes + PAD, 256) }
    pub fn layers(&self) -> usize { self.xt.len() / 2 }
    /// bytes of all expert units (a pool of this size never evicts)
    pub fn all_units_bytes(&self) -> usize { (0..self.layers()).map(|l| self.unit_bytes(l) * self.nexp).sum() }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct XStats { pub faults: u64, pub loads: u64, pub evictions: u64, pub load_bytes: u64, pub load_ns: u64 }

/// Slots of one size. A layer belongs to the class with its unit size.
struct Class {
    unit: usize,
    base: usize,
    /// slot -> (layer, expert) it holds
    slots: Vec<Option<(u16, u16)>>,
    /// clock: referenced since the hand last passed
    refd: Vec<bool>,
    hand: usize,
    free: Vec<u32>,
}

struct State {
    plan: Arc<XPlan>,
    img_dev: u64,
    map: *const u8,
    classes: Vec<Class>,
    layer_class: Vec<usize>,
    /// (layer, expert) -> slot
    where_: Vec<Option<u32>>,
    stats: XStats,
    verbose: bool,
}

pub struct XPool {
    pub plan: Arc<XPlan>,
    pub img: Buf,
    st: Rc<RefCell<State>>,
    /// bytes of the pool (all classes)
    pub pool_bytes: usize,
    pub n_units: usize,
}

impl State {
    fn tab_addr(&self, row: usize, e: usize) -> u64 { self.img_dev + (XTAB_OFF + (row * NE + e) * 4) as u64 }

    /// Make the units of the fault records resident. Returns false if the pool cannot hold them.
    fn repair(&mut self, mem: &dyn RawMem, recs: &[u32]) -> bool {
        let t0 = std::time::Instant::now();
        self.stats.faults += 1;
        // units asked for in this round (a record is one table entry; gate/up and down of a unit both fault)
        let mut want: Vec<(u16, u16)> = recs.iter().map(|&i| ((i as usize / NE / 2) as u16, (i as usize % NE) as u16)).collect();
        want.sort_unstable();
        want.dedup();
        // use bits since the last round -> clock reference bits; then clear them on the device
        let mut used = vec![0u8; XROWS * NE * 4];
        mem.read(self.img_dev + XUSE_OFF as u64, &mut used);
        for c in 0..self.classes.len() {
            for s in 0..self.classes[c].slots.len() {
                if let Some((l, e)) = self.classes[c].slots[s] {
                    let (ig, id) = ((2 * l as usize) * NE + e as usize, (2 * l as usize + 1) * NE + e as usize);
                    if used[ig * 4] != 0 || used[id * 4] != 0 { self.classes[c].refd[s] = true; }
                }
            }
        }
        mem.write(self.img_dev + XUSE_OFF as u64, &vec![0u8; XROWS * NE * 4]);
        // a requested entry (state 1) whose unit is already resident: restore its table entries
        let mut todo = Vec::new();
        for &(l, e) in &want {
            let u = l as usize * NE + e as usize;
            match self.where_[u] {
                Some(s) => self.publish(mem, l as usize, e as usize, s as usize),
                None => todo.push((l, e)),
            }
        }
        for &(l, e) in &todo {
            let c = self.layer_class[l as usize];
            let slot = match self.classes[c].free.pop() {
                Some(s) => s as usize,
                None => {
                    // clock: skip units used since the hand last passed and units of this round
                    let n = self.classes[c].slots.len();
                    let mut victim = None;
                    for _ in 0..2 * n + 1 {
                        let h = self.classes[c].hand;
                        self.classes[c].hand = (h + 1) % n;
                        let (vl, ve) = self.classes[c].slots[h].unwrap();
                        if want.binary_search(&(vl, ve)).is_ok() { continue; }
                        if self.classes[c].refd[h] { self.classes[c].refd[h] = false; continue; }
                        victim = Some(h);
                        break;
                    }
                    let Some(h) = victim else {
                        eprintln!("[inkling] expert pool: one kernel needs more than {n} experts of one size class; raise --vram");
                        return false;
                    };
                    let (vl, ve) = self.classes[c].slots[h].unwrap();
                    mem.write(self.tab_addr(2 * vl as usize, ve as usize), &0u32.to_le_bytes());
                    mem.write(self.tab_addr(2 * vl as usize + 1, ve as usize), &0u32.to_le_bytes());
                    self.where_[vl as usize * NE + ve as usize] = None;
                    self.stats.evictions += 1;
                    h
                }
            };
            // copy the two tensors of the unit from the mapped file into the slot
            let plan = self.plan.clone();
            let (gu, dn) = (plan.xt[2 * l as usize], plan.xt[2 * l as usize + 1]);
            let off = self.classes[c].base + slot * self.classes[c].unit;
            let dn_off = off + al(gu.ebytes + PAD, 256);
            unsafe {
                mem.write(self.img_dev + off as u64, std::slice::from_raw_parts(self.map.add(gu.foff as usize + e as usize * gu.ebytes), gu.ebytes));
                mem.write(self.img_dev + dn_off as u64, std::slice::from_raw_parts(self.map.add(dn.foff as usize + e as usize * dn.ebytes), dn.ebytes));
            }
            self.classes[c].slots[slot] = Some((l, e));
            self.classes[c].refd[slot] = true;
            self.where_[l as usize * NE + e as usize] = Some(slot as u32);
            self.publish(mem, l as usize, e as usize, slot);
            self.stats.loads += 1;
            self.stats.load_bytes += (gu.ebytes + dn.ebytes) as u64;
        }
        self.stats.load_ns += t0.elapsed().as_nanos() as u64;
        if self.verbose { eprintln!("[xpool] fault: {} units asked, {} loaded, {:.1?}", want.len(), todo.len(), t0.elapsed()); }
        true
    }

    fn publish(&self, mem: &dyn RawMem, l: usize, e: usize, slot: usize) {
        let c = &self.classes[self.layer_class[l]];
        let off = c.base + slot * c.unit;
        let dn_off = off + al(self.plan.xt[2 * l].ebytes + PAD, 256);
        mem.write(self.tab_addr(2 * l, e), &((off >> 8) as u32).to_le_bytes());
        mem.write(self.tab_addr(2 * l + 1, e), &((dn_off >> 8) as u32).to_le_bytes());
    }
}

impl XPool {
    /// Smallest pool that can serve every kernel: one kernel can need all 128 experts of a layer (a prefill batch).
    pub fn min_pool_bytes(plan: &XPlan) -> usize {
        let mut sizes: Vec<usize> = (0..plan.layers()).map(|l| plan.unit_bytes(l)).collect();
        sizes.sort_unstable();
        sizes.dedup();
        sizes.iter().map(|u| u * plan.nexp).sum()
    }

    /// Build the image: allocate `plan.dense_end + pool` bytes on the device, upload the dense tensors and register
    /// the fault handler. `pool_budget`: bytes for expert units. `weights`: demand weight per layer (how often a token
    /// runs the layer) to split the budget between the size classes.
    pub fn new(gpu: &Gpu, g: &Gguf, plan: Arc<XPlan>, pool_budget: usize, weights: &[f64]) -> XPool {
        let nl = plan.layers();
        let mut sizes: Vec<usize> = (0..nl).map(|l| plan.unit_bytes(l)).collect();
        sizes.sort_unstable();
        sizes.dedup();
        let layer_class: Vec<usize> = (0..nl).map(|l| sizes.iter().position(|&s| s == plan.unit_bytes(l)).unwrap()).collect();
        // split the budget between the classes by weighted demand, at least 128 slots and at most all units of the class
        let dummy = al(sizes.iter().copied().max().unwrap() + PAD, 4096);
        let budget = pool_budget.max(Self::min_pool_bytes(&plan));
        let demand: Vec<f64> = (0..sizes.len()).map(|c| (0..nl).filter(|&l| layer_class[l] == c).map(|l| weights[l] * sizes[c] as f64).sum()).collect();
        let total_demand: f64 = demand.iter().sum();
        let mut n_slots: Vec<usize> = (0..sizes.len()).map(|c| {
            let all = layer_class.iter().filter(|&&x| x == c).count() * plan.nexp;
            (((budget as f64 * demand[c] / total_demand) as usize) / sizes[c]).clamp(plan.nexp, all)
        }).collect();
        // give what a capped class did not use to the others
        loop {
            let used: usize = (0..sizes.len()).map(|c| n_slots[c] * sizes[c]).sum();
            let mut grew = false;
            for c in 0..sizes.len() {
                let all = layer_class.iter().filter(|&&x| x == c).count() * plan.nexp;
                if n_slots[c] < all && used + sizes[c] <= budget { n_slots[c] += ((budget - used) / sizes[c]).min(all - n_slots[c]).max(1); grew = true; break; }
            }
            if !grew { break; }
        }
        let mut classes = Vec::new();
        let mut off = plan.dense_end + dummy;
        for c in 0..sizes.len() {
            classes.push(Class { unit: sizes[c], base: off, slots: vec![None; n_slots[c]], refd: vec![false; n_slots[c]], hand: 0,
                                 free: (0..n_slots[c] as u32).rev().collect() });
            off += n_slots[c] * sizes[c];
        }
        let total = al(off, 4096);
        let pool_bytes = total - plan.dense_end - dummy;
        let n_units: usize = n_slots.iter().sum();
        let img = gpu.buffer_dev(total);
        // header
        let mut hdr = vec![0u8; HDR];
        hdr[0..4].copy_from_slice(b"INKW");
        hdr[8..16].copy_from_slice(&gpu.ctx_addr().to_le_bytes());
        hdr[16..20].copy_from_slice(&((plan.dense_end >> 8) as u32).to_le_bytes());
        gpu.write(&img, 0, &hdr);
        // dense tensors
        let dense: Vec<(usize, *const u8, usize)> = plan.dense.iter().map(|&(foff, n, ioff)| (ioff as usize, unsafe { g.map.add(foff as usize) } as *const u8, n as usize)).collect();
        gpu.write_many(&img, &dense);
        let st = Rc::new(RefCell::new(State {
            plan: plan.clone(), img_dev: img.dev_addr(), map: g.map, classes, layer_class, where_: vec![None; nl * NE],
            stats: XStats::default(), verbose: std::env::var("INK_XPOOL_LOG").is_ok(),
        }));
        let st2 = st.clone();
        gpu.set_fault_handler(Some(Box::new(move |mem: &dyn RawMem, recs: &[u32]| st2.borrow_mut().repair(mem, recs))));
        let xp = XPool { plan, img, st, pool_bytes, n_units };
        // The pool has a slot for every unit (the compressed models on 12 GB and more): load them all now.
        // A cold pool costs more than these copies. Every fault makes the driver run the launches after it again:
        // a decode of 61 tokens from a cold pool loaded 4.6 GiB in 0.9 s and ran 318,000 launches a second time,
        // and a prefill of 14 tokens took 2.5 s. `INK_XPOOL_PRELOAD=0` keeps the loading on demand.
        if n_units == nl * xp.plan.nexp && std::env::var("INK_XPOOL_PRELOAD").map_or(true, |v| v != "0") {
            xp.preload(gpu);
            // every expert is on the device now and none will leave: the kernels can skip their residency checks
            gpu.set_all_resident();
        }
        xp
    }

    /// Load every unit, in (layer, expert) order, and write the table once. Only when there is a slot for each.
    fn preload(&self, gpu: &Gpu) {
        let t0 = std::time::Instant::now();
        let mut guard = self.st.borrow_mut();
        let st = &mut *guard;
        let plan = st.plan.clone();
        let mut tab = vec![0u8; XROWS * NE * 4];
        // (image offset, address in the mapped file, bytes) of every part: copied together below
        let mut segs: Vec<(usize, *const u8, usize)> = Vec::with_capacity(2 * plan.layers() * plan.nexp);
        for l in 0..plan.layers() {
            let c = st.layer_class[l];
            let (gu, dn) = (plan.xt[2 * l], plan.xt[2 * l + 1]);
            for e in 0..plan.nexp {
                let slot = st.classes[c].free.pop().expect("a slot for every unit") as usize;
                let off = st.classes[c].base + slot * st.classes[c].unit;
                let dn_off = off + al(gu.ebytes + PAD, 256);
                unsafe {
                    segs.push((off, st.map.add(gu.foff as usize + e * gu.ebytes), gu.ebytes));
                    segs.push((dn_off, st.map.add(dn.foff as usize + e * dn.ebytes), dn.ebytes));
                }
                st.classes[c].slots[slot] = Some((l as u16, e as u16));
                st.classes[c].refd[slot] = true;
                st.where_[l * NE + e] = Some(slot as u32);
                tab[(2 * l * NE + e) * 4..][..4].copy_from_slice(&((off >> 8) as u32).to_le_bytes());
                tab[((2 * l + 1) * NE + e) * 4..][..4].copy_from_slice(&((dn_off >> 8) as u32).to_le_bytes());
                st.stats.loads += 1;
                st.stats.load_bytes += (gu.ebytes + dn.ebytes) as u64;
            }
        }
        gpu.write_many(&self.img, &segs);
        gpu.write(&self.img, XTAB_OFF, &tab);
        st.stats.load_ns += t0.elapsed().as_nanos() as u64;
        if st.verbose { eprintln!("[xpool] preload: {} units, {:.1?}", st.stats.loads, t0.elapsed()); }
    }

    pub fn stats(&self) -> XStats { self.st.borrow().stats }
    /// (resident units, capacity in units)
    pub fn fill(&self) -> (usize, usize) {
        let st = self.st.borrow();
        (st.where_.iter().filter(|w| w.is_some()).count(), self.n_units)
    }
}
