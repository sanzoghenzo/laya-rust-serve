//! JEVO-compatible REST API for Laya typed-decision model.
//! 
//! Exposes /v1/systemone and /v1/models endpoints with automatic model
//! file download at startup.

use anyhow::Result;
use axum::extract::{Json, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use clap::Parser;
use laya::{Agent, Options, Question, Response as LayaResponse};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Request body for /v1/systemone
#[derive(Deserialize)]
struct SystemOneRequest {
    state: Value,
    questions: Vec<NamedQuestion>,
}

/// Individual question in the system one request
#[derive(Deserialize)]
struct NamedQuestion {
    id: String,
    #[serde(flatten)]
    question: Question,
}

/// App state shared between handlers
struct AppState {
    agent: Agent,
    model_dir: String,
}

/// CLI args for the API server
#[derive(Parser)]
struct Args {
    /// Checkpoint directory (containing model.safetensors, encoder/, tokenizer/)
    #[arg(long, default_value = "models/laya-base")]
    model: Option<PathBuf>,

    /// Port to listen on (default 8080)
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// cpu, metal, or cuda. Defaults to the best available.
    #[arg(long)]
    device: Option<String>,
}

/// Convert an anyhow error into a JSON error response.
struct AppError(anyhow::Error);

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({ "error": format!("{:#}", self.0) });
        (StatusCode::BAD_REQUEST, Json(body)).into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for AppError {
    fn from(e: E) -> Self {
        AppError(e.into())
    }
}

/// Run the Laya API server.
#[tokio::main]
async fn main() -> Result<(), anyhow::Error> {
    let args = Args::parse();

    let model_dir: String = match args.model {
        Some(p) => p.to_string_lossy().into_owned(),
        None => std::env::var("LAYA_MODEL_DIR")
            .unwrap_or_else(|_| "models/laya-base".to_string()),
    };

    // Download model files if needed
    crate::ensure_model_files(&model_dir).await?;

    eprintln!("loading {} ...", model_dir);

    let t0 = Instant::now();
    let agent = Agent::from_dir(&model_dir, Options::default())?;
    eprintln!(
        "loaded in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let router = Router::new()
        .route("/v1/systemone", post(system_one_handler))
        .route("/v1/models", get(models_handler))
        .with_state(Arc::new(AppState { agent, model_dir }));

    let port = args.port;
    let addr = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;

    eprintln!("\n  http://{addr}/v1/systemone\n  http://{addr}/v1/models\n");

    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    Ok(())
}

/// POST /v1/systemone handler
async fn system_one_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<SystemOneRequest>,
) -> Result<Json<LayaResponse>, AppError> {
    // Convert the request format to laya's internal format
    let questions: Vec<(String, Question)> = req
        .questions
        .into_iter()
        .map(|q| (q.id, q.question))
        .collect();

    // Inference is CPU/GPU-bound and synchronous, so keep it off the async runtime's threads.
    let out = tokio::task::spawn_blocking(move || -> Result<LayaResponse> {
        st.agent.system_one(&req.state, &questions)
    })
    .await?
    .map_err(|e| AppError(e))?;

    Ok(Json(out))
}

/// GET /v1/models handler
async fn models_handler(
    State(st): State<Arc<AppState>>,
) -> Json<ModelsResponse> {
    let response = ModelsResponse {
        models: vec![st.model_dir.clone()],
        default: st.model_dir.clone(),
    };
    Json(response)
}

/// Info about available models
#[derive(Serialize)]
struct ModelsResponse {
    models: Vec<String>,
    default: String,
}

/// Ensure model files are present in the given directory.
/// Downloads from HuggingFace if any are missing.
async fn ensure_model_files(model_dir: &str) -> Result<()> {
    // If model dir already has all required files, skip
    let required_files = [
        "model.safetensors",
        "encoder/config.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "rl_agent_config.json",
    ];

    let model_path = std::path::Path::new(model_dir);
    let mut missing = Vec::new();
    for f in &required_files {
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
        model_dir,
        missing
    );

    let base_url = "https://huggingface.co/convaiinnovations/laya/resolve/main";

    // Download each missing file
    for f in &missing {
        let dest = model_path.join(f);
        let url = format!("{}/{}", base_url, f);
        eprintln!("  Downloading {} ...", f);

        // Download using reqwest in a blocking task
        let client = reqwest::Client::new();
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
