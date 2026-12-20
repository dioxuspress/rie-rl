//! CLI entrypoint for `rie-rl-py2wasm`.
//!
//! Subcommands:
//! - `emit   --input model.safetensors --output policy_wasm.rs [--activation tanh|relu]`
//! - `verify --input model.safetensors --probes golden_probes.json [--max-diff 1e-6]`
//! - `bench  --input model.safetensors [--iters 200000]`

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use rie_rl_py2wasm::codegen::emit_nostd_rust;
use rie_rl_py2wasm::loader::{Activation, load_pytorch_safetensors};
use rie_rl_py2wasm::{GoldenProbeFile, verify_probes};
use serde::Serialize;

const USAGE: &str = "Usage:\n  rie-rl-py2wasm emit   --input <model.safetensors> --output <policy.rs> [--activation tanh|relu]\n  rie-rl-py2wasm verify --input <model.safetensors> --probes <golden_probes.json> [--max-diff 1e-6] [--activation tanh|relu]\n  rie-rl-py2wasm bench  --input <model.safetensors> [--iters 200000] [--activation tanh|relu]";

#[derive(Serialize)]
struct EmitReport {
  input: String,
  output: String,
  topology: String,
  activation: String,
  total_params: usize,
  has_obs_norm: bool,
  generated_bytes: usize,
}

#[derive(Serialize)]
struct BenchReport {
  topology: String,
  activation: String,
  total_params: usize,
  iters: usize,
  elapsed_ms: f64,
  ns_per_step: f64,
  inferences_per_sec: f64,
}

fn take_arg(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
  args.next().ok_or_else(|| format!("{flag} requires a value"))
}

fn run() -> Result<(), String> {
  let mut args = env::args().skip(1);
  let Some(subcmd) = args.next() else {
    return Err(USAGE.to_string());
  };

  if subcmd == "--help" || subcmd == "-h" {
    println!("{USAGE}");
    return Ok(());
  }

  let mut input_path: Option<PathBuf> = None;
  let mut output_path: Option<PathBuf> = None;
  let mut probes_path: Option<PathBuf> = None;
  let mut activation: Option<Activation> = None;
  let mut max_diff: f32 = 1e-6;
  let mut iters: usize = 200_000;

  while let Some(flag) = args.next() {
    match flag.as_str() {
      "--input" | "-i" => input_path = Some(PathBuf::from(take_arg(&mut args, &flag)?)),
      "--output" | "-o" => output_path = Some(PathBuf::from(take_arg(&mut args, &flag)?)),
      "--probes" | "-p" => probes_path = Some(PathBuf::from(take_arg(&mut args, &flag)?)),
      "--activation" => {
        let raw = take_arg(&mut args, &flag)?;
        activation = Some(Activation::parse(&raw).map_err(|e| e.to_string())?);
      }
      "--max-diff" => {
        let raw = take_arg(&mut args, &flag)?;
        max_diff = raw.parse::<f32>().map_err(|e| format!("invalid --max-diff '{raw}': {e}"))?;
      }
      "--iters" => {
        let raw = take_arg(&mut args, &flag)?;
        iters = raw.parse::<usize>().map_err(|e| format!("invalid --iters '{raw}': {e}"))?;
      }
      other => return Err(format!("unknown option '{other}'\n{USAGE}")),
    }
  }

  let input = input_path.ok_or_else(|| format!("missing --input\n{USAGE}"))?;
  let raw_bytes =
    fs::read(&input).map_err(|e| format!("failed to read '{}': {e}", input.display()))?;
  let model = load_pytorch_safetensors(&raw_bytes, activation).map_err(|e| e.to_string())?;

  match subcmd.as_str() {
    "emit" => {
      let output = output_path.ok_or_else(|| format!("missing --output\n{USAGE}"))?;
      let code = emit_nostd_rust(&model);
      if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
      {
        fs::create_dir_all(parent)
          .map_err(|e| format!("failed to create '{}': {e}", parent.display()))?;
      }
      fs::write(&output, &code)
        .map_err(|e| format!("failed to write '{}': {e}", output.display()))?;
      let report = EmitReport {
        input: input.display().to_string(),
        output: output.display().to_string(),
        topology: model.topology_string(),
        activation: model.activation.as_str().to_string(),
        total_params: model.total_params(),
        has_obs_norm: model.obs_norm.is_some(),
        generated_bytes: code.len(),
      };
      let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
      println!("{json}");
      Ok(())
    }
    "verify" => {
      let probes_file = probes_path.ok_or_else(|| format!("missing --probes\n{USAGE}"))?;
      let probes_text = fs::read_to_string(&probes_file)
        .map_err(|e| format!("failed to read '{}': {e}", probes_file.display()))?;
      let parsed: GoldenProbeFile = serde_json::from_str(&probes_text)
        .map_err(|e| format!("failed to parse '{}': {e}", probes_file.display()))?;
      let report = verify_probes(&model, &parsed, max_diff)?;
      let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
      println!("{json}");
      if !report.passed {
        return Err(format!(
          "golden verification FAILED: max_abs_diff={:.3e} > tol={:.3e} or action mismatch ({}/{})",
          report.max_abs_diff, report.tolerance, report.action_matches, report.num_probes
        ));
      }
      Ok(())
    }
    "bench" => {
      if iters == 0 {
        return Err("--iters must be >= 1".to_string());
      }
      let obs: Vec<f32> =
        (0..model.input_dim()).map(|i| ((i as f32) * 0.13 - 0.25).sin()).collect();
      let mut out = vec![0.0f32; model.output_dim()];
      let max_w = model.max_layer_width();
      let mut buf_a = vec![0.0f32; max_w];
      let mut buf_b = vec![0.0f32; max_w];

      // Warmup
      for _ in 0..1000 {
        model
          .forward_into(black_box(&obs), &mut out, &mut buf_a, &mut buf_b)
          .map_err(|e| e.to_string())?;
        black_box(&out);
      }

      let start = Instant::now();
      for _ in 0..iters {
        model
          .forward_into(black_box(&obs), &mut out, &mut buf_a, &mut buf_b)
          .map_err(|e| e.to_string())?;
        black_box(&out);
      }
      let elapsed_s = start.elapsed().as_secs_f64();
      let ns_per_step = (elapsed_s * 1e9) / (iters as f64);
      let inferences_per_sec = (iters as f64) / elapsed_s;

      let report = BenchReport {
        topology: model.topology_string(),
        activation: model.activation.as_str().to_string(),
        total_params: model.total_params(),
        iters,
        elapsed_ms: elapsed_s * 1000.0,
        ns_per_step,
        inferences_per_sec,
      };
      let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
      println!("{json}");
      Ok(())
    }
    other => Err(format!("unknown subcommand '{other}'\n{USAGE}")),
  }
}

fn main() -> ExitCode {
  match run() {
    Ok(()) => ExitCode::SUCCESS,
    Err(err) => {
      eprintln!("{err}");
      ExitCode::FAILURE
    }
  }
}
