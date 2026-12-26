//! Parity and API tests for the `d1-decision` decision provider: the six reference cases
//! against their recorded readout probabilities, plus the decision API surface.

use std::path::Path;

use d1_decision::nums::{count_f64, tokens_usize};
use std::sync::Arc;
use std::time::Instant;

use d1_decision::cuda::enforce_rtx2000_env;
use d1_decision::engine::{
    DecisionBackend, DecisionService, MockDecisionBackend, Rtx2000Engine, build_decision_response,
    resolve_model_dir,
};
use d1_decision::prompt::{D1Tokenizer, PreparedDecision, QuestionSpec};
use d1_decision::server::{AppState, MAX_CONCURRENT_DECISIONS, handle_request};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Debug, Deserialize)]
struct RefFixture {
    cases: Vec<RefCase>,
}

#[derive(Debug, Deserialize)]
struct RefCase {
    name: String,
    state: Option<Value>,
    questions: IndexMap<String, QuestionSpec>,
    trunk_ids: Vec<i32>,
    branch_ids: Vec<Vec<i32>>,
    readout_groups: IndexMap<String, Vec<Vec<usize>>>,
    raw_probs: IndexMap<String, Vec<f64>>,
    result: Value,
}

fn load_fixture() -> RefFixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/d1_reference.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    serde_json::from_str(&text).expect("parse d1_reference.json")
}

#[test]
fn cpu_prompt_and_readout_match_reference() {
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/d1-3b")
        .canonicalize()
        .expect("resolve ../../models/d1-3b");
    let tok = D1Tokenizer::from_model_dir(&model_dir).expect("load tokenizer");
    let fixture = load_fixture();

    for case in &fixture.cases {
        let prep = PreparedDecision::prepare(&tok, &case.state, &case.questions)
            .unwrap_or_else(|e| panic!("prepare failed for {}: {e}", case.name));
        assert_eq!(prep.trunk_ids, case.trunk_ids, "trunk_ids mismatch for {}", case.name);
        assert_eq!(prep.branch_ids, case.branch_ids, "branch_ids mismatch for {}", case.name);
        for (idx, name) in prep.question_names.iter().enumerate() {
            let expected_groups = &case.readout_groups[name];
            assert_eq!(&prep.readout_groups[idx], expected_groups, "readout_groups mismatch for {}::{name}", case.name);
        }
        let expected_tokens = case.result["usage"]["input_tokens"].as_u64().map(tokens_usize).unwrap();
        assert_eq!(prep.input_tokens, expected_tokens, "input_tokens mismatch for {}", case.name);
    }
}

#[test]
fn cpu_http_api_routes_and_validation() {
    let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
        .build()
        .expect("build monoio runtime");
    rt.block_on(async {
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/d1-3b")
            .canonicalize()
            .expect("resolve ../../models/d1-3b");
        let tok = Arc::new(D1Tokenizer::from_model_dir(&model_dir).expect("load tokenizer"));
        let service = DecisionService {
            tokenizer: tok,
            backend: Arc::new(MockDecisionBackend),
            model_id: "LiquidAI/d1-3B".to_string(),
            served_models: vec!["LiquidAI/d1-3B".to_string(), "d1-3b".to_string()],
        };
        let state = AppState::new(service, MAX_CONCURRENT_DECISIONS);

        assert_eq!(handle_request(&state, "GET", "/health", &[]).await.status, 200);
        assert_eq!(handle_request(&state, "GET", "/v1/models", &[]).await.status, 200);
        assert_eq!(handle_request(&state, "GET", "/v1/models/d1-3b", &[]).await.status, 200);
        assert_eq!(handle_request(&state, "GET", "/v1/models/nope", &[]).await.status, 404);

        let payload = json!({
            "state": "I was charged twice this month.",
            "questions": {
                "refund": {"type": "noul", "instructions": "Is this a refund request?"},
                "team": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": "Charges", "tech": "Bugs"}
                }
            }
        });
        let resp = handle_request(&state, "POST", "/v1/decisions", payload.to_string().as_bytes()).await;
        assert_eq!(resp.status, 200);

        let img_payload = json!({
            "state": null,
            "images": ["data:image/jpeg;base64,AAAA"],
            "questions": {"q": {"type": "noul", "instructions": "Test?"}}
        });
        let resp = handle_request(&state, "POST", "/v1/decisions", img_payload.to_string().as_bytes()).await;
        assert_eq!(resp.status, 400);

        let huge_payload = json!({
            "state": "token ".repeat(35_000),
            "questions": {"q": {"type": "noul", "instructions": "Too long?"}}
        });
        let resp = handle_request(&state, "POST", "/v1/decisions", huge_payload.to_string().as_bytes()).await;
        assert_eq!(resp.status, 400);

        assert_eq!(handle_request(&state, "GET", "/metrics", &[]).await.status, 200);
    });
}

#[test]
fn rtx2000_numerical_parity_and_bench() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::env::set_current_dir(&repo_root).expect("chdir to repo root");
    enforce_rtx2000_env().expect("enforce RTX 2000 env");

    let model_dir = resolve_model_dir().expect("resolve ./models/d1-3b");
    let tok = D1Tokenizer::from_model_dir(&model_dir).expect("load tokenizer");
    let engine = Rtx2000Engine::load_from_dir(&model_dir).expect("load RTX 2000 engine");
    let fixture = load_fixture();

    println!("[rtx2000] loaded in {:.2}s | vram_used={:.1} MiB", engine.load_seconds, engine.vram_used_mib);

    let mut max_abs_diff = 0.0f64;
    for case in &fixture.cases {
        let prep = PreparedDecision::prepare(&tok, &case.state, &case.questions).unwrap();
        let probs = engine.eval_prepared(&prep).unwrap();
        let resp = build_decision_response(&prep, &probs);

        for (idx, name) in prep.question_names.iter().enumerate() {
            let ref_p = &case.raw_probs[name];
            let got_p = &probs[idx];
            assert_eq!(got_p.len(), ref_p.len());
            for (&g, &r) in got_p.iter().zip(ref_p.iter()) {
                let d = (g - r).abs();
                if d > max_abs_diff {
                    max_abs_diff = d;
                }
                assert!(d < 0.03, "prob mismatch for {}::{name}: got={got_p:?} ref={ref_p:?} (diff={d:.5})", case.name);
            }
            if let Some(ref_choice) = case.result["answers"][name]["choice"].as_str() {
                assert_eq!(resp["answers"][name]["choice"].as_str().unwrap(), ref_choice);
            }
            if let Some(ref_noul) = case.result["answers"][name]["noul"].as_f64() {
                assert_eq!(resp["answers"][name]["noul"].as_f64().unwrap() >= 0.5, ref_noul >= 0.5);
            }
        }
        println!("[rtx2000] PASS {:<34} tokens={:<5} max_diff_so_far={:.5}", case.name, prep.input_tokens, max_abs_diff);
    }

    for bench_idx in [0usize, 1, 5] {
        let case = &fixture.cases[bench_idx];
        let prep = PreparedDecision::prepare(&tok, &case.state, &case.questions).unwrap();
        for _ in 0..3 {
            let _ = engine.eval_prepared(&prep).unwrap();
        }
        let iters = if bench_idx == 5 { 10 } else { 20 };
        let mut times_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = engine.eval_prepared(&prep).unwrap();
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = times_ms[times_ms.len() / 2];
        let min = times_ms[0];
        let tok_s = count_f64(prep.input_tokens) / (p50 / 1000.0);
        println!("[rtx2000] BENCH {:<32} tokens={:<5} p50={:.3} ms min={:.3} ms ({:.0} tok/s)", case.name, prep.input_tokens, p50, min, tok_s);
    }
    println!("[rtx2000] ALL 6 REFERENCE CASES PASSED | global_max_abs_prob_diff={max_abs_diff:.5}");
}

/// Static TLA+ spec conformance smoke check against `specs/DecisionEndpoint.tla` verifying that
/// a canonical `/health` + rejected `/v1/decisions` + completed `/v1/decisions` sequence satisfies
/// the formal model; live runtime behavior is exercised by the endpoint tests in `ds-server` and
/// the GPU parity test above.
#[test]
fn everystate_conform_decision_endpoint_trace() {
    use std::io::Write as _;
    let trace = [
        r#"{"state":{"ready":true,"inFlight":0,"http2xx":0,"http4xx":0,"http5xx":0,"httpTotal":0,"admissionRejects":0,"decisionsTotal":0,"lastRoute":"none","lastStatus":0,"validationViolation":false,"capacityViolation":false}}"#,
        r#"{"state":{"ready":true,"inFlight":0,"http2xx":1,"http4xx":0,"http5xx":0,"httpTotal":1,"admissionRejects":0,"decisionsTotal":0,"lastRoute":"/health","lastStatus":200,"validationViolation":false,"capacityViolation":false}}"#,
        r#"{"state":{"ready":true,"inFlight":0,"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":1,"decisionsTotal":0,"lastRoute":"/v1/decisions","lastStatus":400,"validationViolation":false,"capacityViolation":false}}"#,
        r#"{"state":{"ready":true,"inFlight":1,"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":1,"decisionsTotal":0,"lastRoute":"/v1/decisions","lastStatus":400,"validationViolation":false,"capacityViolation":false}}"#,
        r#"{"state":{"ready":true,"inFlight":0,"http2xx":2,"http4xx":1,"http5xx":0,"httpTotal":3,"admissionRejects":1,"decisionsTotal":1,"lastRoute":"/v1/decisions","lastStatus":200,"validationViolation":false,"capacityViolation":false}}"#,
    ];
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cfg_path = root.join("specs/DecisionEndpoint.cfg");
    let spec_path = root.join("specs/DecisionEndpoint.tla");
    if spec_path.exists()
        && cfg_path.exists()
        && std::process::Command::new("everystate")
            .arg("--version")
            .output()
            .is_ok()
    {
        let tmp = std::env::temp_dir().join(format!(
            "ds_decision_endpoint_conform_{}.jsonl",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&tmp).expect("create trace");
            for line in &trace {
                writeln!(f, "{line}").expect("write trace");
            }
        }
        let out = std::process::Command::new("everystate")
            .args(["conform", "-config"])
            .arg(&cfg_path)
            .arg("-trace")
            .arg(&tmp)
            .arg(&spec_path)
            .output()
            .expect("run everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "DecisionEndpoint conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
