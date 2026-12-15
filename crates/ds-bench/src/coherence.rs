//! Model-output quality checks for `ds-bench`.
//!
//! Two independent gates, both of which *execute* what the model produced instead of judging it
//! by appearance: the first-output Python coherence check parses and runs the fenced script, and
//! the longform check evolves a 100x100 Game-of-Life grid two steps and compares every one of the
//! 20,000 cell transitions against the exact Conway B3/S23 rule. A plausible-looking answer that
//! does not run or does not match therefore fails, and the reciept records the failure text.

use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde_json::json;

use crate::nums::tokens_usize;
use crate::receipt::{CoherenceResult, LongformRubyGolResult};

pub(crate) fn run_python_coherence_check(
    url: &str,
    deadline: Instant,
) -> Result<CoherenceResult> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let body = json!({
        "model": "current",
        "instructions": "You are a precise Python coding assistant.",
        "input": "Write a minimal self-contained Python script defining fib(n) that asserts fib(10) == 55 and prints the result. Wrap the code in a single ```python code block.",
        "stream": false,
        "max_output_tokens": 512,
        "temperature": 0.0,
        "reasoning": { "effort": "low" }
    });

    let agent = ureq::AgentBuilder::new()
        .timeout(remaining.min(Duration::from_secs(60)))
        .build();
    let resp: serde_json::Value = agent.post(url).send_json(&body)?.into_json()?;

    let output_text = resp
        .get("output_text")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let has_reasoning = resp
        .get("output")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .any(|i| i.get("type").and_then(|t| t.as_str()) == Some("reasoning"))
        });

    let Some(code) = extract_python_block(output_text) else {
        return Ok(CoherenceResult {
            passed: false,
            has_reasoning,
            extracted_python_lines: 0,
            python_stdout: String::new(),
            error: Some(format!(
                "no ```python code block found in output_text: {output_text:?}"
            )),
        });
    };

    let lines = code.lines().count();
    let py_check = "import ast, sys; src = sys.stdin.read(); ast.parse(src); exec(compile(src, '<coherence>', 'exec'), {'__name__': '__main__'})";
    let mut cmd = std::process::Command::new("uv");
    cmd.args(["run", "--no-project", "python", "-c", py_check])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = cmd.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write as _;
        stdin.write_all(code.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();

    let passed = out.status.success() && stdout.contains("55");
    Ok(CoherenceResult {
        passed,
        has_reasoning,
        extracted_python_lines: lines,
        python_stdout: stdout,
        error: if passed {
            None
        } else {
            Some(format!("python exit={:?} stderr={stderr}", out.status.code()))
        },
    })
}

fn extract_python_block(text: &str) -> Option<String> {
    let start_marker = "```python";
    let start = text.find(start_marker)?;
    let rest = &text[start + start_marker.len()..];
    let rest = rest.strip_prefix('\r').unwrap_or(rest);
    let rest = rest.strip_prefix('\n').unwrap_or(rest);
    let end = rest.find("```")?;
    Some(rest[..end].to_string())
}

pub(crate) fn extract_ruby_block(text: &str) -> Option<String> {
    for marker in ["```ruby", "```rb"] {
        if let Some(start) = text.find(marker) {
            let rest = &text[start + marker.len()..];
            let rest = rest.strip_prefix('\r').unwrap_or(rest);
            let rest = rest.strip_prefix('\n').unwrap_or(rest);
            if let Some(end) = rest.find("```") {
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

fn parse_gol_grid(val: &serde_json::Value, name: &str) -> Result<Vec<Vec<u8>>> {
    let rows = val
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{name} is not a JSON array"))?;
    ensure!(
        rows.len() == 100,
        "{name} has {} rows (expected 100)",
        rows.len()
    );
    let mut grid = Vec::with_capacity(100);
    for (r_idx, row_val) in rows.iter().enumerate() {
        let cols = row_val
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("{name}[{r_idx}] is not a JSON array"))?;
        ensure!(
            cols.len() == 100,
            "{name}[{r_idx}] has {} cols (expected 100)",
            cols.len()
        );
        let mut row = Vec::with_capacity(100);
        for (c_idx, cell) in cols.iter().enumerate() {
            let v = match cell.as_u64() {
                Some(0) => 0u8,
                Some(1) => 1u8,
                _ => match cell.as_bool() {
                    Some(false) => 0u8,
                    Some(true) => 1u8,
                    None => bail!(
                        "{name}[{r_idx}][{c_idx}] must be 0 or 1 (got {cell})"
                    ),
                },
            };
            row.push(v);
        }
        grid.push(row);
    }
    Ok(grid)
}

pub(crate) fn gol_step_100x100(grid: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut next = vec![vec![0u8; 100]; 100];
    for r in 0..100usize {
        for c in 0..100usize {
            let mut neighbors = 0u8;
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    if dr == 0 && dc == 0 {
                        continue;
                    }
                    let nr = r.cast_signed() + dr;
                    let nc = c.cast_signed() + dc;
                    if (0..100).contains(&nr) && (0..100).contains(&nc) {
                        neighbors += grid[nr.cast_unsigned()][nc.cast_unsigned()];
                    }
                }
            }
            next[r][c] = match (grid[r][c], neighbors) {
                (1, 2 | 3) | (0, 3) => 1,
                _ => 0,
            };
        }
    }
    next
}

pub(crate) fn verify_ruby_gol_json(stdout: &str) -> Result<[usize; 3]> {
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim())
        .with_context(|| format!("Ruby GOL stdout is not valid JSON (len={})", stdout.len()))?;
    let g0 = parse_gol_grid(
        parsed
            .get("step0")
            .ok_or_else(|| anyhow::anyhow!("missing JSON key \"step0\""))?,
        "step0",
    )?;
    let g1 = parse_gol_grid(
        parsed
            .get("step1")
            .ok_or_else(|| anyhow::anyhow!("missing JSON key \"step1\""))?,
        "step1",
    )?;
    let g2 = parse_gol_grid(
        parsed
            .get("step2")
            .ok_or_else(|| anyhow::anyhow!("missing JSON key \"step2\""))?,
        "step2",
    )?;

    let alive = |g: &[Vec<u8>]| -> usize {
        g.iter()
            .map(|row| row.iter().map(|&v| usize::from(v)).sum::<usize>())
            .sum()
    };
    let a0 = alive(&g0);
    let a1 = alive(&g1);
    let a2 = alive(&g2);
    ensure!(
        (100..=9_900).contains(&a0),
        "step0 does not look like a random 100x100 grid (alive={a0}/10000)"
    );

    let exp1 = gol_step_100x100(&g0);
    ensure!(
        g1 == exp1,
        "step1 does not match exact Conway B3/S23 evolution of step0"
    );
    let exp2 = gol_step_100x100(&g1);
    ensure!(
        g2 == exp2,
        "step2 does not match exact Conway B3/S23 evolution of step1"
    );
    Ok([a0, a1, a2])
}

/// Longform coding quality check: asks the model to write a working Ruby Conway's Game of Life
/// implementation on a random 100x100 grid computing two steps forward, runs `ruby -c` and `ruby`,
/// and verifies all 20,000 cell transitions (`step0 -> step1 -> step2`) cell-for-cell!
pub(crate) fn run_ruby_gol_longform_check(
    url: &str,
    deadline: Instant,
) -> Result<LongformRubyGolResult> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let body = json!({
        "model": "current",
        "instructions": "You are an expert Ruby engineer. Write clean, complete, bug-free Ruby code.",
        "input": "Write a self-contained Ruby script that implements Conway's Game of Life on a 100x100 grid using standard B3/S23 rules with dead (non-wrapping) borders. Initialize a random 100x100 grid of 0 and 1 integers (each cell alive with ~50% probability), calculate two steps forward (step0 -> step1 -> step2), and print ONLY a single JSON object to stdout with keys \"step0\", \"step1\", and \"step2\" (each a 100x100 array of 0/1 integers). Use require 'json'. Wrap the complete script in a single ```ruby code block.",
        "stream": false,
        "max_output_tokens": 2048,
        "temperature": 0.0,
        "reasoning": { "effort": "low" }
    });

    let agent = ureq::AgentBuilder::new()
        .timeout(remaining.min(Duration::from_secs(90)))
        .build();
    let resp: serde_json::Value = agent.post(url).send_json(&body)?.into_json()?;

    let output_text = resp
        .get("output_text")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let output_tokens = resp
        .pointer("/usage/output_tokens")
        .and_then(serde_json::Value::as_u64)
        .map(tokens_usize);
    let has_reasoning = resp
        .get("output")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .any(|i| i.get("type").and_then(|t| t.as_str()) == Some("reasoning"))
        });

    let Some(code) = extract_ruby_block(output_text) else {
        let snippet: String = output_text.chars().take(300).collect();
        return Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: 0,
            alive_counts: None,
            error: Some(format!("no ```ruby code block found in output_text: {snippet:?}")),
        });
    };

    let lines = code.lines().count();
    let run_ruby = |args: &[&str]| -> Result<std::process::Output> {
        let mut cmd = std::process::Command::new("ruby");
        cmd.args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = cmd.spawn().context("spawn ruby")?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write as _;
            stdin.write_all(code.as_bytes())?;
        }
        Ok(child.wait_with_output()?)
    };

    let syn = run_ruby(&["-c", "-"])?;
    if !syn.status.success() {
        let stderr = String::from_utf8_lossy(&syn.stderr).trim().to_string();
        return Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: None,
            error: Some(format!("ruby -c syntax check failed: {stderr}")),
        });
    }

    let out = run_ruby(&["-"])?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: None,
            error: Some(format!("ruby exit={:?} stderr={stderr}", out.status.code())),
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    match verify_ruby_gol_json(&stdout) {
        Ok(alive_counts) => Ok(LongformRubyGolResult {
            passed: true,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: Some(alive_counts),
            error: None,
        }),
        Err(e) => Ok(LongformRubyGolResult {
            passed: false,
            has_reasoning,
            output_tokens,
            extracted_ruby_lines: lines,
            alive_counts: None,
            error: Some(format!("{e:#}")),
        }),
    }
}
