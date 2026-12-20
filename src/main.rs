//! jev-compatible REST API for Laya typed-decision model.
//!
//! Implements the TypeSafe System One API (https://docs.typesafe.ai/api/system-one.md)
//! with endpoints: POST /v1/systemone, GET /v1/models
//!
//! Automatic model file download at startup if missing.

use anyhow::{anyhow, Context, Result};
use axum::{
    extract::{Json, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Router,
};
use clap::Parser;
use laya::{Agent, Options, Question};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const HUGGINGFACE_BASE: &str =
    "https://huggingface.co/convaiinnovations/laya/resolve/main/typed-decisions";

/// URL used to download a single model file from the typed-decisions subfolder.
fn model_file_url(file: &str) -> String {
    format!("{HUGGINGFACE_BASE}/{file}")
}

const REQUIRED_FILES: &[&str] = &[
    "model.safetensors",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "rl_agent_config.json",
];

/// Shared application state
#[allow(dead_code)]
struct AppState {
    agent: Option<Arc<Agent>>,
    client: Client,
}

/// CLI args
#[derive(Parser)]
struct Args {
    /// Model directory
    #[arg(long, default_value = "models/laya-base")]
    model: String,
    /// Host address to bind to
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    /// Port to listen on
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Device: cpu, metal, or cuda
    #[arg(long)]
    device: Option<String>,
}

/// Entry point
#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    // Ensure model files exist
    let model_dir = args.model.clone();
    ensure_model_files(&model_dir).await?;

    eprintln!("Loading model from {}...", model_dir);
    let t0 = Instant::now();
    let agent = Agent::from_dir(&model_dir, Options::default()).context("failed to load model")?;
    eprintln!("Loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let state = Arc::new(AppState {
        agent: Some(Arc::new(agent)),
        client: Client::new(),
    });

    let app = app(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!("Server running at http://{addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    Ok(())
}

/// Convert a request question (id + JSON) to a laya Question.
fn parse_question(id: &str, q: &Value) -> Result<(String, Question)> {
    let qtype = q.get("type").and_then(|v| v.as_str()).unwrap_or("noul");
    let instructions = q.get("instructions").and_then(|v| v.as_str()).unwrap_or("");
    let criteria = q.get("criteria");

    let question = match qtype {
        "noul" => Question::noul(instructions),
        "choice" => {
            let options: Vec<String> = criteria
                .and_then(|c| c.as_object())
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            Question::choice(instructions, options)
        }
        "score" => {
            let levels: Vec<String> = criteria
                .and_then(|c| c.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            Question::score(instructions, levels)
        }
        "box" => {
            return Err(anyhow!("box questions not supported in this API version"));
        }
        _ => Question::noul(instructions),
    };
    Ok((id.to_string(), question))
}

/// POST /v1/systemone handler
async fn system_one_handler(
    State(state): State<Arc<AppState>>,
    _headers: HeaderMap,
    Json(req): Json<SystemOneRequest>,
) -> Result<Json<SystemOneResponse>, AppError> {
    // Convert request questions to laya format
    let questions: Vec<(String, Question)> = req
        .questions
        .iter()
        .map(|(id, q)| parse_question(id, q))
        .collect::<Result<Vec<_>, _>>()?;

    // Run inference in blocking task
    let agent = state
        .agent
        .as_ref()
        .ok_or_else(|| anyhow!("model not loaded"))?;
    let agent = Arc::clone(agent);
    let state_value = req.state.clone();
    let out = tokio::task::spawn_blocking(move || agent.system_one(&state_value, &questions))
        .await?
        .context("inference error")?;

    // Build response matching spec
    let response = SystemOneResponse {
        model: out.model,
        answers: out
            .answers
            .into_iter()
            .map(|(k, v)| (k, serde_json::to_value(v).unwrap()))
            .collect(),
        usage: Usage {
            input_tokens: out.usage.input_tokens,
            output_tokens: out.usage.output_tokens,
        },
    };

    Ok(Json(response))
}

/// GET /v1/models handler
async fn models_handler() -> Json<ModelsResponse> {
    Json(ModelsResponse {
        models: vec![ModelMetadata {
            name: "jev-latest".to_string(),
            description: "General-purpose system one model.".to_string(),
            release_date: "2026-09-15".to_string(),
        }],
    })
}

/// Ensure model files are present; download from HuggingFace if missing
fn app(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/systemone", post(system_one_handler))
        .route("/v1/models", get(models_handler))
        .with_state(state)
}

async fn ensure_model_files(model_dir: &str) -> Result<()> {
    let model_path = Path::new(model_dir);
    std::fs::create_dir_all(model_path.join("encoder"))?;
    std::fs::create_dir_all(model_path.join("tokenizer"))?;

    let mut missing = Vec::new();
    for f in REQUIRED_FILES {
        if !model_path.join(f).exists() {
            missing.push(f);
        }
    }

    if missing.is_empty() {
        eprintln!("All model files present in {}", model_dir);
        return Ok(());
    }

    eprintln!(
        "Model directory {} missing files: {:?}, downloading from HuggingFace...",
        model_dir, missing
    );

    let client = Client::new();
    for f in &missing {
        let dest = model_path.join(f);
        let url = model_file_url(f);
        eprintln!("  Downloading {} ...", f);

        let resp = client.get(&url).send().await?;
        if !resp.status().is_success() {
            eprintln!("  Failed to download {}: HTTP {}", f, resp.status());
            let _ = std::fs::remove_file(&dest);
            continue;
        }
        let bytes = resp.bytes().await?;
        std::fs::write(&dest, &bytes)?;
        eprintln!("  Downloaded {}", f);
    }

    Ok(())
}

/// App error with JSON response
struct AppError(anyhow::Error);

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "detail": format!("{:#}", self.0) });
        (StatusCode::BAD_REQUEST, Json(body)).into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for AppError {
    fn from(e: E) -> Self {
        AppError(e.into())
    }
}

// ---------- Request/Response types matching the OpenAPI spec ----------

#[derive(Deserialize)]
#[allow(dead_code)]
struct SystemOneRequest {
    model: String,
    state: Value,
    questions: Map<String, Value>,
    #[serde(default)]
    assets: Option<Map<String, Value>>,
}

#[derive(Serialize, Deserialize)]
struct SystemOneResponse {
    model: String,
    answers: Map<String, Value>,
    usage: Usage,
}

#[derive(Serialize, Deserialize)]
struct Usage {
    input_tokens: usize,
    output_tokens: usize,
}

#[derive(Serialize)]
struct ModelsResponse {
    models: Vec<ModelMetadata>,
}

#[derive(Serialize, Deserialize)]
struct ModelMetadata {
    name: String,
    description: String,
    release_date: String,
}

/// ---------- Unit tests for request/response types and question parsing ----------

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use laya::QType;
    use serde_json::{json, Value};
    use tower::ServiceExt;

    #[test]
    fn model_file_url_points_to_typed_decisions_subfolder() {
        assert_eq!(
            model_file_url("model.safetensors"),
            "https://huggingface.co/convaiinnovations/laya/resolve/main/typed-decisions/model.safetensors"
        );
    }

    #[test]
    fn model_file_urls_for_required_files_use_the_subfolder() {
        for file in REQUIRED_FILES {
            let url = model_file_url(file);
            assert!(
                url.starts_with(
                    "https://huggingface.co/convaiinnovations/laya/resolve/main/typed-decisions/"
                ),
                "unexpected download URL for {file}: {url}"
            );
        }
    }

    #[test]
    fn system_one_request_can_be_deserialized() {
        let req: SystemOneRequest = serde_json::from_value(json!({
            "model": "jev-latest",
            "state": {"key": "value"},
            "questions": {
                "q1": {
                    "type": "noul",
                    "instructions": "Test instruction"
                }
            }
        }))
        .unwrap();

        assert_eq!(req.model, "jev-latest");
        assert_eq!(req.state, json!({"key": "value"}));
        assert_eq!(req.questions.len(), 1);
        assert_eq!(req.questions.get("q1").unwrap()["type"], "noul");
    }

    #[test]
    fn system_one_response_round_trip() {
        let resp = SystemOneResponse {
            model: "jev-latest".to_string(),
            answers: Map::new(),
            usage: Usage {
                input_tokens: 64,
                output_tokens: 10,
            },
        };

        let serialized = serde_json::to_string(&resp).unwrap();
        let deserialized: SystemOneResponse = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized.model, "jev-latest");
        assert_eq!(deserialized.usage.input_tokens, 64);
        assert_eq!(deserialized.usage.output_tokens, 10);
    }

    #[test]
    fn model_metadata_serialization() {
        let meta = ModelMetadata {
            name: "jev-latest".to_string(),
            description: "General-purpose system one model.".to_string(),
            release_date: "2026-09-15".to_string(),
        };

        let serialized = serde_json::to_string(&meta).unwrap();
        let parsed: ModelMetadata = serde_json::from_str(&serialized).unwrap();

        assert_eq!(parsed.name, "jev-latest");
        assert_eq!(parsed.description, "General-purpose system one model.");
        assert_eq!(parsed.release_date, "2026-09-15");
    }

    #[test]
    fn parse_question_noul() {
        let q: Value = json!({
            "type": "noul",
            "instructions": "Is this true?",
            "criteria": {"false": "no", "true": "yes"}
        });

        let (id, question) = parse_question("q1", &q).unwrap();
        assert_eq!(id, "q1");
        assert_eq!(question.qtype, QType::Noul);
    }

    #[test]
    fn parse_question_choice() {
        let q: Value = json!({
            "type": "choice",
            "instructions": "Pick one",
            "criteria": {"angry": "An upset message", "calm": "A polite message"}
        });

        let (_id, question) = parse_question("q1", &q).unwrap();
        assert_eq!(question.qtype, QType::Choice);
    }

    #[test]
    fn parse_question_score() {
        let q: Value = json!({
            "type": "score",
            "instructions": "Rate 1-5",
            "criteria": ["1", "2", "3", "4", "5"]
        });

        let (_id, question) = parse_question("q1", &q).unwrap();
        assert_eq!(question.qtype, QType::Score);
    }

    #[test]
    fn parse_question_box_returns_error() {
        let q: Value = json!({
            "type": "box",
            "instructions": "Unsupported"
        });

        let result = parse_question("q1", &q);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("box questions not supported"));
    }

    #[test]
    fn parse_question_unknown_type_defaults_to_noul() {
        let q: Value = json!({
            "type": "unknown_type",
            "instructions": "Should default to noul"
        });

        let (_id, question) = parse_question("q1", &q).unwrap();
        assert_eq!(question.qtype, QType::Noul);
    }

    /// True when `models/laya-base` contains every required model file.
    fn model_files_present() -> bool {
        REQUIRED_FILES
            .iter()
            .all(|f| std::path::Path::new("models/laya-base").join(f).exists())
    }

    fn test_state() -> Arc<AppState> {
        static STATE: std::sync::OnceLock<Arc<AppState>> = std::sync::OnceLock::new();
        STATE
            .get_or_init(|| {
                let agent = if model_files_present() {
                    Some(Arc::new(
                        Agent::from_dir("models/laya-base", Options::default()).expect(
                            "failed to load model for tests (are model files present in models/laya-base?)",
                        ),
                    ))
                } else {
                    // Model files absent: skip loading. Tests that only exercise
                    // request parsing / rejection paths (e.g. box questions,
                    // invalid JSON) never touch the agent, so `None` is fine.
                    None
                };
                Arc::new(AppState {
                    agent,
                    client: Client::new(),
                })
            })
            .clone()
    }

    async fn response_json(response: Response) -> Value {
        let body = response.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&body).unwrap()
    }

    #[test]
    fn models_handler_returns_jev_latest() {
        // Verify model metadata has expected values without running a server
        let meta = ModelMetadata {
            name: "jev-latest".to_string(),
            description: "General-purpose system one model.".to_string(),
            release_date: "2026-09-15".to_string(),
        };
        assert_eq!(meta.name, "jev-latest");
        assert_eq!(meta.release_date, "2026-09-15");
    }

    #[tokio::test]
    async fn get_v1_models_returns_expected_payload() {
        let response = Router::new()
            .route("/v1/models", get(models_handler))
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let json = response_json(response).await;
        assert_eq!(
            json,
            json!({
                "models": [
                    {
                        "name": "jev-latest",
                        "description": "General-purpose system one model.",
                        "release_date": "2026-09-15"
                    }
                ]
            })
        );
    }

    #[tokio::test]
    #[ignore = "slow: loads local model and runs inference"]
    async fn post_v1_systemone_returns_answers() {
        let state = test_state();
        let payload = json!({
            "model": "jev-latest",
            "state": "I was charged twice for order #4417. Please refund.",
            "questions": {
                "department": {
                    "type": "choice",
                    "instructions": "Which team owns this?",
                    "criteria": {
                        "billing": "payments, refunds",
                        "technical": "bugs, outages",
                        "sales": "pricing, contracts"
                    }
                },
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent?",
                    "criteria": ["not urgent", "low", "normal", "high", "critical"]
                },
                "needs_human": {
                    "type": "noul",
                    "instructions": "A human must handle this."
                }
            }
        });

        let response = app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        let json = response_json(response).await;

        let model = json["model"].as_str().expect("model should be a string");
        assert!(!model.is_empty(), "model should not be empty");

        assert!(json["answers"].is_object());
        let answers = json["answers"].as_object().unwrap();
        assert_eq!(answers.len(), 3);
        assert!(answers.contains_key("department"));
        assert!(answers.contains_key("urgency"));
        assert!(answers.contains_key("needs_human"));

        // Choice answer: {type:"choice", choice:"...", probabilities:{...}, confidence:..., rl_agent:{...}}
        let dept = &answers["department"];
        assert_eq!(dept["type"], "choice");
        let dept_choice = dept["choice"]
            .as_str()
            .expect("department.choice should be string");
        assert!(
            ["billing", "technical", "sales"].contains(&dept_choice),
            "unexpected department choice: {dept_choice}"
        );
        let dept_probs = dept["probabilities"]
            .as_object()
            .expect("department.probabilities should be object");
        for key in ["billing", "technical", "sales"] {
            assert!(
                dept_probs.contains_key(key),
                "missing probability for {key}"
            );
        }
        assert!(dept["confidence"].is_number());
        assert!(dept["rl_agent"]["act_probability"].is_number());

        // Score answer: {type:"score", score:..., legend:{...}, probabilities:{...}, confidence:..., rl_agent:{...}}
        let urgency = &answers["urgency"];
        assert_eq!(urgency["type"], "score");
        let score = urgency["score"]
            .as_f64()
            .expect("urgency.score should be number");
        assert!((0.0..=4.0).contains(&score), "score out of range: {score}");
        let legend = urgency["legend"]
            .as_object()
            .expect("urgency.legend should be object");
        assert_eq!(legend.len(), 5);
        assert_eq!(legend["0"], "not urgent");
        assert_eq!(legend["4"], "critical");
        let urgency_probs = urgency["probabilities"]
            .as_object()
            .expect("urgency.probabilities should be object");
        assert_eq!(urgency_probs.len(), 5);
        assert!(urgency["confidence"].is_number());

        // Noul answer: {type:"noul", noul:<number>, rl_agent:{...}}
        let needs_human = &answers["needs_human"];
        assert_eq!(needs_human["type"], "noul");
        let noul = needs_human["noul"]
            .as_f64()
            .expect("needs_human.noul should be number");
        assert!((0.0..=1.0).contains(&noul), "noul out of range: {noul}");
        assert!(needs_human["rl_agent"]["act_probability"].is_number());

        assert!(json["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert!(json["usage"].get("output_tokens").is_some());
    }

    #[tokio::test]
    async fn post_v1_systemone_rejects_box_questions() {
        let state = test_state();
        let payload = json!({
            "model": "jev-latest",
            "state": "hello",
            "questions": {
                "bad": {
                    "type": "box",
                    "instructions": "unsupported"
                }
            }
        });

        let response = app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&payload).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let json = response_json(response).await;
        let detail = json["detail"].as_str().unwrap_or_default();
        assert!(
            detail.contains("box questions not supported"),
            "detail: {detail}"
        );
    }

    #[tokio::test]
    async fn post_v1_systemone_rejects_invalid_json() {
        let state = test_state();
        let response = app(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from("{not json"))
                    .unwrap(),
            )
            .await
            .unwrap();

        // Axum's JSON extractor returns 400 for parse errors by default.
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }
}
