//! Loads a .dynm model with Dyne's mlp-core (reduced build for microcontrollers: at most 2048 parameters) and evaluates
//! it on every row of an input file (raw little-endian f64, n_in values per row), writing the outputs (raw f64) to the
//! output file. Prints the load code and the model's shape. Used by stokes's scripts/dynm_check.py.
//! Written by an AI assistant (Claude Code).
//!
//! Usage: dynm-check MODEL.dynm INPUTS.f64 OUTPUTS.f64
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert_eq!(a.len(), 4, "usage: dynm-check MODEL.dynm INPUTS.f64 OUTPUTS.f64");
    let bytes = std::fs::read(&a[1]).expect("read model");
    let mut m: Box<mlp_core::Mlp> = Box::new(mlp_core::new_mlp());
    assert!(bytes.len() <= mlp_core::LOAD_CAP, "model larger than mlp-core's load buffer ({} bytes)", mlp_core::LOAD_CAP);
    m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
    let code = m.model_load(bytes.len());
    println!("load {} n_in {} layers {} params {}", code, m.n_in(), m.n_layers(), m.n_params());
    assert_eq!(code, mlp_core::LOAD_OK, "mlp-core refused the model");
    let n_in = m.n_in();
    let n_out = m.n_out();
    let raw = std::fs::read(&a[2]).expect("read inputs");
    let x: Vec<f64> = raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(x.len() % n_in, 0, "inputs are not whole rows");
    let mut out = std::fs::File::create(&a[3]).expect("create outputs");
    let mut y = vec![0.0f64; n_out];
    for row in x.chunks_exact(n_in) {
        assert_eq!(m.eval_point(row, &mut y), n_out as i32);
        for v in &y {
            out.write_all(&v.to_le_bytes()).expect("write");
        }
    }
}
