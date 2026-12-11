//! Runs Dyne's heat2d-actor on one block (all faces outer faces) and writes, as raw little-endian f64
//! (row j = y index, then i), the field after dyne_init2d (`<out>.init`) and after the given number of
//! steps (`<out>.final`). Used by stokes's check V9 (scripts/v9.py). Written by an AI assistant (Claude Code).
//!
//! Usage: dyne-dump-heat NX NY H ALPHA DT STEPS KIND_W KIND_E KIND_S KIND_N VAL_W VAL_E VAL_S VAL_N OUT
//! KIND: 0 = fixed value (Dirichlet), 2 = zero gradient.
use std::io::Write;

fn arg<T: std::str::FromStr>(a: &[String], i: usize) -> T {
    a[i].parse().unwrap_or_else(|_| panic!("bad argument {}: {}", i, a[i]))
}

fn dump(path: &str, n: u32) {
    let mut f = std::fs::File::create(path).expect("create");
    for k in 0..n {
        f.write_all(&heat2d_actor::dyne_get(k).to_le_bytes()).expect("write");
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert_eq!(a.len(), 16, "see the usage in the source");
    let (nx, ny): (u32, u32) = (arg(&a, 1), arg(&a, 2));
    let (h, alpha, dt): (f64, f64, f64) = (arg(&a, 3), arg(&a, 4), arg(&a, 5));
    let steps: u64 = arg(&a, 6);
    for f in 0..4u32 {
        let kind: u32 = arg(&a, 7 + f as usize);
        let val: f64 = arg(&a, 11 + f as usize);
        heat2d_actor::dyne_set_face(f, kind, val.to_bits());
    }
    let out = &a[15];
    assert_eq!(heat2d_actor::dyne_init2d(nx, ny, 0, 0, h, alpha, dt), 0, "dyne_init2d failed");
    dump(&format!("{out}.init"), nx * ny);
    for _ in 0..steps {
        assert_eq!(heat2d_actor::dyne_step(), 0, "dyne_step failed");
    }
    dump(&format!("{out}.final"), nx * ny);
}
