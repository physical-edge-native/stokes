//! Runs Dyne's wave2d-actor on one block (all faces outer faces) and writes, as raw little-endian f64
//! (row j = y index, then i), the field after dyne_init2d (`<out>.init`), and after the given number of
//! steps the current field (`<out>.final`) and the previous one (`<out>.prev`). Used by stokes's check
//! V9 (scripts/v9.py). Written by an AI assistant (Claude Code).
//!
//! With one more argument, a file of sources (one per line: x0 y0 vx vy amp sigma freq on off), the sources are
//! added with dyne_source_add (dyne#320) and Dyne's own source density of every step is written to `<out>.q`.
//!
//! Usage: dyne-dump-wave NX NY H C DT STEPS KIND_W KIND_E KIND_S KIND_N VAL_W VAL_E VAL_S VAL_N
//!                       IC GX GY SIGMA ABSORB_BITS OUT
//! KIND: 0 = fixed value (Dirichlet), 2 = zero gradient. IC: 0 sin mode, 1 Gaussian, 2 cos mode.
use std::io::Write;

fn arg<T: std::str::FromStr>(a: &[String], i: usize) -> T {
    a[i].parse().unwrap_or_else(|_| panic!("bad argument {}: {}", i, a[i]))
}

fn dump(path: &str, n: u32, prev: bool) {
    let mut f = std::fs::File::create(path).expect("create");
    for k in 0..n {
        let v = if prev { wave2d_actor::get_prev(k) } else { wave2d_actor::dyne_get(k) };
        f.write_all(&v.to_le_bytes()).expect("write");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() == 21 || a.len() == 22, "see the usage in the source");
    let (nx, ny): (u32, u32) = (arg(&a, 1), arg(&a, 2));
    let (h, c, dt): (f64, f64, f64) = (arg(&a, 3), arg(&a, 4), arg(&a, 5));
    let steps: u64 = arg(&a, 6);
    for f in 0..4u32 {
        let kind: u32 = arg(&a, 7 + f as usize);
        let val: f64 = arg(&a, 11 + f as usize);
        wave2d_actor::dyne_set_face(f, kind, val.to_bits());
    }
    // Configuration keys of dyne_wire::abi::wave2d: 0 IC, 4 GX, 5 GY, 6 SIGMA, 7 ABSORB.
    wave2d_actor::dyne_cfg(0, arg(&a, 15));
    wave2d_actor::dyne_cfg(4, arg(&a, 16));
    wave2d_actor::dyne_cfg(5, arg(&a, 17));
    wave2d_actor::dyne_cfg(6, arg(&a, 18));
    wave2d_actor::dyne_cfg(7, arg(&a, 19));
    let out = &a[20];
    let mut copy = field_source::Sources::new();
    if a.len() == 22 {
        // One source per line: x0 y0 vx vy amp sigma freq on off (dyne_source_add's arguments, dyne#320)
        for line in std::fs::read_to_string(&a[21]).expect("read sources").lines() {
            let v: Vec<&str> = line.split_whitespace().collect();
            if v.is_empty() {
                continue;
            }
            assert_eq!(v.len(), 9, "a source line has 9 values");
            let f = |i: usize| -> f64 { v[i].parse().expect("number") };
            let u = |i: usize| -> u64 { v[i].parse().expect("integer") };
            let s = field_source::Source { x0: f(0), y0: f(1), vx: f(2), vy: f(3), amp: f(4), sigma: f(5), freq: f(6), on: u(7), off: u(8) };
            assert!(wave2d_actor::dyne_source_add(s.x0, s.y0, s.vx, s.vy, s.amp, s.sigma, s.freq, s.on, s.off) >= 0, "source rejected");
            assert!(copy.add(s) >= 0);
        }
    }
    assert_eq!(wave2d_actor::dyne_init2d(nx, ny, 0, 0, h, c, dt), 0, "dyne_init2d failed");
    dump(&format!("{out}.init"), nx * ny, false);
    let mut qfile = if copy.is_empty() { None } else { Some(std::fs::File::create(format!("{out}.q")).expect("create")) };
    for step in 0..steps {
        if let Some(f) = qfile.as_mut() {
            // Dyne's own source density for this step, at every point (row j, then i)
            for j in 0..ny as i64 {
                for i in 0..nx as i64 {
                    f.write_all(&copy.value(i, j, h, dt, step).to_le_bytes()).expect("write");
                }
            }
        }
        assert_eq!(wave2d_actor::dyne_step(), 0, "dyne_step failed");
    }
    dump(&format!("{out}.final"), nx * ny, false);
    dump(&format!("{out}.prev"), nx * ny, true);
}
