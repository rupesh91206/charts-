use axum::{
    extract::{Multipart, Path, Query, State},
    http::{header, StatusCode},
    response::IntoResponse,
    routing::{delete, get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::Row;
use std::path::PathBuf;
use tokio::fs;
use uuid::Uuid;

use crate::{
    auth::{create_jwt, AuthUser},
    error::ApiError,
    market,
    state::AppState,
};

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/auth/register", post(register))
        .route("/api/auth/login", post(login))
        .route("/api/patterns", get(list_patterns).post(create_pattern))
        .route("/api/patterns/:pattern_id", delete(delete_pattern))
        .route("/api/patterns/:pattern_id/images", get(list_images).post(upload_images))
        .route("/api/patterns/:pattern_id/images/:image_id", delete(delete_image))
        .route("/api/patterns/:pattern_id/images/:image_id/file", get(view_image))
        .route("/api/patterns/:pattern_id/train", post(start_training))
        .route("/api/patterns/:pattern_id/training-runs", get(list_training_runs))
        .route("/api/patterns/:pattern_id/model-versions", get(list_model_versions))
        .route("/api/market/providers", get(get_providers))
        .route("/api/market/providers/select", post(select_provider))
        .route("/api/market/universe/sync", post(sync_universe))
        .route("/api/scans", get(list_scans).post(start_scan))
        .route("/api/scans/:scan_id/results", get(get_scan_results))
        .route("/api/scans/:scan_id/export/csv", get(export_csv))
        .route("/api/backtests", get(list_backtests).post(run_backtest))
        .route("/api/alerts", get(list_alerts).post(create_alert))
        .route("/api/alerts/notifications", get(list_notifications))
        .route("/api/audit-logs", get(list_audit_logs))
        .with_state(state)
}

async fn health() -> Json<Value> {
    Json(json!({ "status": "ok", "service": "pattern-scanner-rust" }))
}

#[derive(Deserialize)]
struct RegisterReq {
    username: String,
    email: String,
    password: String,
}

#[derive(Deserialize)]
struct LoginReq {
    username: String,
    password: String,
}

async fn register(State(st): State<AppState>, Json(req): Json<RegisterReq>) -> Result<Json<Value>, ApiError> {
    let username = req.username.trim().to_string();
    let email = req.email.trim().to_lowercase();
    if username.len() < 3 || req.password.len() < 8 {
        return Err(ApiError::bad_request("Username (>=3) and password (>=8) are required."));
    }

    let hash = bcrypt::hash(&req.password, bcrypt::DEFAULT_COST)
        .map_err(|e| ApiError::internal(e.to_string()))?;

    let row = sqlx::query(
        "INSERT INTO users (username, email, password_hash, role) VALUES ($1, $2, $3, 'ANALYST') RETURNING id, username, email, role"
    )
    .bind(&username)
    .bind(&email)
    .bind(&hash)
    .fetch_one(&st.db)
    .await
    .map_err(|e| ApiError::conflict(format!("Registration failed: {e}")))?;

    let id: Uuid = row.get("id");
    let role: String = row.get("role");
    let token = create_jwt(id, &username, &role, &st.config.jwt_secret).map_err(ApiError::internal)?;

    Ok(Json(json!({
        "token": token,
        "user": { "id": id, "username": username, "email": email, "role": role }
    })))
}

async fn login(State(st): State<AppState>, Json(req): Json<LoginReq>) -> Result<Json<Value>, ApiError> {
    let row = sqlx::query("SELECT id, username, email, password_hash, role, active FROM users WHERE username = $1")
        .bind(req.username.trim())
        .fetch_optional(&st.db)
        .await?
        .ok_or_else(|| ApiError::bad_request("Invalid username or password"))?;

    let active: bool = row.get("active");
    if !active {
        return Err(ApiError::conflict("Account is disabled"));
    }
    let hash: String = row.get("password_hash");
    if !bcrypt::verify(&req.password, &hash).unwrap_or(false) {
        return Err(ApiError::bad_request("Invalid username or password"));
    }

    let id: Uuid = row.get("id");
    let username: String = row.get("username");
    let email: String = row.get("email");
    let role: String = row.get("role");
    let token = create_jwt(id, &username, &role, &st.config.jwt_secret).map_err(ApiError::internal)?;

    Ok(Json(json!({
        "token": token,
        "user": { "id": id, "username": username, "email": email, "role": role }
    })))
}

#[derive(Deserialize)]
struct CreatePatternReq {
    name: String,
    category: String,
    description: Option<String>,
    timeframe: String,
}

async fn list_patterns(State(st): State<AppState>, user: AuthUser) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query(
        "SELECT id, name, category, description, timeframe, status, active_model_version_id, created_at, updated_at
         FROM reference_patterns WHERE user_id = $1 ORDER BY updated_at DESC"
    )
    .bind(user.id)
    .fetch_all(&st.db)
    .await?;

    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "name": r.get::<String, _>("name"),
        "category": r.get::<String, _>("category"),
        "description": r.get::<Option<String>, _>("description"),
        "timeframe": r.get::<String, _>("timeframe"),
        "status": r.get::<String, _>("status"),
        "activeModelVersionId": r.get::<Option<Uuid>, _>("active_model_version_id"),
        "createdAt": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
        "updatedAt": r.get::<chrono::DateTime<chrono::Utc>, _>("updated_at"),
    })).collect()))
}

async fn create_pattern(
    State(st): State<AppState>,
    user: AuthUser,
    Json(req): Json<CreatePatternReq>,
) -> Result<Json<Value>, ApiError> {
    if !["5m", "15m", "30m", "1h", "1d", "1wk"].contains(&req.timeframe.as_str()) {
        return Err(ApiError::bad_request("Unsupported timeframe"));
    }
    let row = sqlx::query(
        "INSERT INTO reference_patterns (user_id, name, category, description, timeframe)
         VALUES ($1, $2, $3, $4, $5)
         RETURNING id, name, category, description, timeframe, status, created_at, updated_at"
    )
    .bind(user.id)
    .bind(req.name.trim())
    .bind(req.category.trim())
    .bind(&req.description)
    .bind(&req.timeframe)
    .fetch_one(&st.db)
    .await?;

    Ok(Json(json!({
        "id": row.get::<Uuid, _>("id"),
        "name": row.get::<String, _>("name"),
        "category": row.get::<String, _>("category"),
        "description": row.get::<Option<String>, _>("description"),
        "timeframe": row.get::<String, _>("timeframe"),
        "status": row.get::<String, _>("status"),
        "createdAt": row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
        "updatedAt": row.get::<chrono::DateTime<chrono::Utc>, _>("updated_at"),
    })))
}

async fn delete_pattern(
    State(st): State<AppState>,
    user: AuthUser,
    Path(pattern_id): Path<Uuid>,
) -> Result<StatusCode, ApiError> {
    let res = sqlx::query("DELETE FROM reference_patterns WHERE id = $1 AND user_id = $2")
        .bind(pattern_id)
        .bind(user.id)
        .execute(&st.db)
        .await?;
    if res.rows_affected() == 0 {
        return Err(ApiError::not_found("Pattern not found"));
    }
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct UploadQuery {
    label: Option<String>,
    timeframe: Option<String>,
    notes: Option<String>,
}

async fn list_images(
    State(st): State<AppState>,
    user: AuthUser,
    Path(pattern_id): Path<Uuid>,
) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query(
        "SELECT i.id, i.pattern_id, i.original_filename, i.content_type, i.file_size_bytes, i.label, i.timeframe, i.notes, i.preprocessing_status, i.extracted_features, i.created_at
         FROM reference_pattern_images i
         JOIN reference_patterns p ON p.id = i.pattern_id
         WHERE i.pattern_id = $1 AND p.user_id = $2
         ORDER BY i.created_at DESC"
    )
    .bind(pattern_id)
    .bind(user.id)
    .fetch_all(&st.db)
    .await?;

    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "patternId": r.get::<Uuid, _>("pattern_id"),
        "originalFilename": r.get::<String, _>("original_filename"),
        "contentType": r.get::<String, _>("content_type"),
        "fileSizeBytes": r.get::<i64, _>("file_size_bytes"),
        "label": r.get::<String, _>("label"),
        "timeframe": r.get::<String, _>("timeframe"),
        "notes": r.get::<Option<String>, _>("notes"),
        "preprocessingStatus": r.get::<String, _>("preprocessing_status"),
        "extractedFeatures": r.get::<Option<Value>, _>("extracted_features"),
        "createdAt": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })).collect()))
}

async fn upload_images(
    State(st): State<AppState>,
    user: AuthUser,
    Path(pattern_id): Path<Uuid>,
    Query(q): Query<UploadQuery>,
    mut multipart: Multipart,
) -> Result<Json<Vec<Value>>, ApiError> {
    let pat = sqlx::query("SELECT timeframe FROM reference_patterns WHERE id = $1 AND user_id = $2")
        .bind(pattern_id)
        .bind(user.id)
        .fetch_optional(&st.db)
        .await?
        .ok_or_else(|| ApiError::not_found("Pattern not found"))?;

    let pat_tf: String = pat.get("timeframe");
    let tf = q.timeframe.unwrap_or(pat_tf);
    let label = q.label.unwrap_or_else(|| "POSITIVE".into()).to_uppercase();
    if label != "POSITIVE" && label != "NEGATIVE" {
        return Err(ApiError::bad_request("Label must be POSITIVE or NEGATIVE"));
    }

    let dir = PathBuf::from(&st.config.upload_dir).join(pattern_id.to_string());
    fs::create_dir_all(&dir).await.map_err(|e| ApiError::internal(e.to_string()))?;

    let mut saved = Vec::new();
    while let Some(field) = multipart.next_field().await.map_err(|e| ApiError::bad_request(e.to_string()))? {
        let filename = field.file_name().unwrap_or("chart.png").to_string();
        let content_type = field.content_type().unwrap_or("image/png").to_string();
        let bytes = field.bytes().await.map_err(|e| ApiError::bad_request(e.to_string()))?;
        if bytes.is_empty() || bytes.len() > 10 * 1024 * 1024 {
            return Err(ApiError::bad_request("File must be non-empty and <= 10MB"));
        }
        let is_png = bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]);
        let is_jpg = bytes.starts_with(&[0xFF, 0xD8, 0xFF]);
        if !is_png && !is_jpg {
            return Err(ApiError::bad_request("Only valid PNG, JPG, or JPEG images are supported"));
        }

        let ext = if is_png { "png" } else { "jpg" };
        let dest = dir.join(format!("{}.{ext}", Uuid::new_v4()));
        fs::write(&dest, &bytes).await.map_err(|e| ApiError::internal(e.to_string()))?;
        let dest_str = dest.to_string_lossy().to_string();

        // Call Python ML Service for preprocessing (best effort)
        let mut features: Option<Value> = None;
        let mut prep_status = "PENDING".to_string();
        if let Ok(resp) = st
            .http
            .post(format!("{}/api/v1/preprocess", st.config.ml_service_url))
            .header("X-ML-API-KEY", &st.config.ml_service_api_key)
            .json(&json!({ "image_path": dest_str }))
            .send()
            .await
        {
            if let Ok(body) = resp.json::<Value>().await {
                if let Some(f) = body.get("features") {
                    features = Some(f.clone());
                    prep_status = "PROCESSED".into();
                }
            }
        }

        let row = sqlx::query(
            "INSERT INTO reference_pattern_images (pattern_id, original_filename, stored_path, content_type, file_size_bytes, label, timeframe, notes, extracted_features, preprocessing_status)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
             RETURNING id, created_at"
        )
        .bind(pattern_id)
        .bind(&filename)
        .bind(&dest_str)
        .bind(&content_type)
        .bind(bytes.len() as i64)
        .bind(&label)
        .bind(&tf)
        .bind(&q.notes)
        .bind(&features)
        .bind(&prep_status)
        .fetch_one(&st.db)
        .await?;

        saved.push(json!({
            "id": row.get::<Uuid, _>("id"),
            "patternId": pattern_id,
            "originalFilename": filename,
            "contentType": content_type,
            "fileSizeBytes": bytes.len(),
            "label": label,
            "timeframe": tf,
            "preprocessingStatus": prep_status,
            "extractedFeatures": features,
            "createdAt": row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
        }));
    }

    Ok(Json(saved))
}

async fn delete_image(
    State(st): State<AppState>,
    user: AuthUser,
    Path((pattern_id, image_id)): Path<(Uuid, Uuid)>,
) -> Result<StatusCode, ApiError> {
    let row = sqlx::query(
        "DELETE FROM reference_pattern_images i USING reference_patterns p
         WHERE i.id = $1 AND i.pattern_id = $2 AND p.id = i.pattern_id AND p.user_id = $3
         RETURNING i.stored_path"
    )
    .bind(image_id)
    .bind(pattern_id)
    .bind(user.id)
    .fetch_optional(&st.db)
    .await?;

    if let Some(r) = row {
        let p: String = r.get("stored_path");
        let _ = fs::remove_file(p).await;
        return Ok(StatusCode::NO_CONTENT);
    }
    Err(ApiError::not_found("Image not found"))
}

async fn view_image(
    State(st): State<AppState>,
    user: AuthUser,
    Path((pattern_id, image_id)): Path<(Uuid, Uuid)>,
) -> Result<impl IntoResponse, ApiError> {
    let row = sqlx::query(
        "SELECT i.stored_path, i.content_type FROM reference_pattern_images i
         JOIN reference_patterns p ON p.id = i.pattern_id
         WHERE i.id = $1 AND i.pattern_id = $2 AND p.user_id = $3"
    )
    .bind(image_id)
    .bind(pattern_id)
    .bind(user.id)
    .fetch_optional(&st.db)
    .await?
    .ok_or_else(|| ApiError::not_found("Image not found"))?;

    let path: String = row.get("stored_path");
    let ct: String = row.get("content_type");
    let data = fs::read(path).await.map_err(|_| ApiError::not_found("Image file missing on disk"))?;
    Ok(([(header::CONTENT_TYPE, ct)], data))
}

#[derive(Deserialize)]
struct TrainReq {
    architecture: Option<String>,
    epochs: Option<i32>,
    #[serde(rename = "learningRate")]
    learning_rate: Option<f64>,
}

async fn start_training(
    State(st): State<AppState>,
    user: AuthUser,
    Path(pattern_id): Path<Uuid>,
    Json(req): Json<TrainReq>,
) -> Result<Json<Value>, ApiError> {
    let _ = sqlx::query("SELECT id FROM reference_patterns WHERE id = $1 AND user_id = $2")
        .bind(pattern_id)
        .bind(user.id)
        .fetch_optional(&st.db)
        .await?
        .ok_or_else(|| ApiError::not_found("Pattern not found"))?;

    let imgs = sqlx::query("SELECT stored_path, label FROM reference_pattern_images WHERE pattern_id = $1")
        .bind(pattern_id)
        .fetch_all(&st.db)
        .await?;

    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for r in imgs {
        let lbl: String = r.get("label");
        let p: String = r.get("stored_path");
        if lbl == "POSITIVE" { pos.push(p); } else { neg.push(p); }
    }
    if pos.len() < 2 || neg.is_empty() {
        return Err(ApiError::bad_request("Need at least 2 POSITIVE and 1 NEGATIVE image to train."));
    }

    let arch = req.architecture.unwrap_or_else(|| "RESNET18".into()).to_uppercase();
    let epochs = req.epochs.unwrap_or(15);
    let lr = req.learning_rate.unwrap_or(0.0005);

    let run_row = sqlx::query(
        "INSERT INTO model_training_runs (pattern_id, architecture, epochs, learning_rate, status, progress_percent, started_at)
         VALUES ($1, $2, $3, $4, 'RUNNING', 20, NOW()) RETURNING id"
    )
    .bind(pattern_id)
    .bind(&arch)
    .bind(epochs)
    .bind(lr)
    .fetch_one(&st.db)
    .await?;
    let run_id: Uuid = run_row.get("id");

    let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM model_versions WHERE pattern_id = $1")
        .bind(pattern_id)
        .fetch_one(&st.db)
        .await?;
    let vtag = format!("v{}", count + 1);

    let ml_resp = st
        .http
        .post(format!("{}/api/v1/train", st.config.ml_service_url))
        .header("X-ML-API-KEY", &st.config.ml_service_api_key)
        .json(&json!({
            "pattern_id": pattern_id.to_string(),
            "version_tag": vtag,
            "architecture": arch,
            "positive_image_paths": pos,
            "negative_image_paths": neg,
            "epochs": epochs,
            "learning_rate": lr
        }))
        .send()
        .await
        .map_err(|e| ApiError::unavailable(format!("ML service unreachable: {e}")))?
        .json::<Value>()
        .await
        .map_err(|e| ApiError::internal(format!("Invalid ML response: {e}")))?;

    let mv_row = sqlx::query(
        "INSERT INTO model_versions (pattern_id, version_tag, architecture, artifact_path, centroid_embedding, calibration_params, validation_accuracy, validation_f1, validation_auc, false_positive_rate, is_active)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, TRUE) RETURNING id"
    )
    .bind(pattern_id)
    .bind(&vtag)
    .bind(&arch)
    .bind(ml_resp["artifact_path"].as_str())
    .bind(&ml_resp["centroid_embedding"])
    .bind(&ml_resp["calibration_params"])
    .bind(ml_resp["validation_accuracy"].as_f64())
    .bind(ml_resp["validation_f1"].as_f64())
    .bind(ml_resp["validation_auc"].as_f64())
    .bind(ml_resp["false_positive_rate"].as_f64())
    .fetch_one(&st.db)
    .await?;
    let mv_id: Uuid = mv_row.get("id");

    sqlx::query("UPDATE reference_patterns SET status = 'TRAINED', active_model_version_id = $1, updated_at = NOW() WHERE id = $2")
        .bind(mv_id)
        .bind(pattern_id)
        .execute(&st.db)
        .await?;

    sqlx::query("UPDATE model_training_runs SET model_version_id = $1, status = 'COMPLETED', progress_percent = 100, metrics = $2, completed_at = NOW() WHERE id = $3")
        .bind(mv_id)
        .bind(&ml_resp)
        .bind(run_id)
        .execute(&st.db)
        .await?;

    Ok(Json(json!({
        "id": run_id,
        "patternId": pattern_id,
        "architecture": arch,
        "status": "COMPLETED",
        "progressPercent": 100,
        "metrics": ml_resp
    })))
}

async fn list_training_runs(
    State(st): State<AppState>,
    Path(pattern_id): Path<Uuid>,
) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query(
        "SELECT id, pattern_id, architecture, epochs, learning_rate, status, progress_percent, metrics, error_message, started_at, completed_at
         FROM model_training_runs WHERE pattern_id = $1 ORDER BY created_at DESC"
    )
    .bind(pattern_id)
    .fetch_all(&st.db)
    .await?;
    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "patternId": r.get::<Uuid, _>("pattern_id"),
        "architecture": r.get::<String, _>("architecture"),
        "epochs": r.get::<i32, _>("epochs"),
        "learningRate": r.get::<f64, _>("learning_rate"),
        "status": r.get::<String, _>("status"),
        "progressPercent": r.get::<i32, _>("progress_percent"),
        "metrics": r.get::<Option<Value>, _>("metrics"),
        "errorMessage": r.get::<Option<String>, _>("error_message"),
    })).collect()))
}

async fn list_model_versions(
    State(st): State<AppState>,
    Path(pattern_id): Path<Uuid>,
) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query(
        "SELECT id, version_tag, architecture, validation_accuracy, validation_f1, validation_auc, false_positive_rate, is_active, created_at
         FROM model_versions WHERE pattern_id = $1 ORDER BY created_at DESC"
    )
    .bind(pattern_id)
    .fetch_all(&st.db)
    .await?;
    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "versionTag": r.get::<String, _>("version_tag"),
        "architecture": r.get::<String, _>("architecture"),
        "validationAccuracy": r.get::<Option<f64>, _>("validation_accuracy"),
        "validationF1": r.get::<Option<f64>, _>("validation_f1"),
        "validationAuc": r.get::<Option<f64>, _>("validation_auc"),
        "falsePositiveRate": r.get::<Option<f64>, _>("false_positive_rate"),
        "active": r.get::<bool, _>("is_active"),
        "createdAt": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })).collect()))
}

async fn get_providers(State(st): State<AppState>) -> Result<Json<Value>, ApiError> {
    let active = st.active_provider.read().await.clone();
    let mut count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM stock_master WHERE is_active = TRUE")
        .fetch_one(&st.db)
        .await?;
    if count == 0 && active.eq_ignore_ascii_case("UPSTOX") {
        if let Ok(resp) = st.http
            .get(format!("{}/api/v1/upstox/universe?exchange=NSE&count_only=true", st.config.ml_service_url))
            .send()
            .await
        {
            if let Ok(v) = resp.json::<Value>().await {
                if let Some(c) = v["count"].as_i64() {
                    count = c;
                }
            }
        }
    }
    let mut cfg = st.config.clone();
    if cfg.upstox_access_token.is_empty() {
        let _ = dotenvy::dotenv();
        let _ = dotenvy::from_filename("../.env");
        cfg.upstox_access_token = std::env::var("UPSTOX_ACCESS_TOKEN").unwrap_or_default();
    }
    Ok(Json(json!({
        "providers": market::list_providers(&cfg, &active),
        "universeCount": count
    })))
}

async fn select_provider(State(st): State<AppState>, Json(body): Json<Value>) -> Result<Json<Value>, ApiError> {
    let name = body["provider"].as_str().ok_or_else(|| ApiError::bad_request("Missing provider"))?;
    *st.active_provider.write().await = name.to_uppercase();
    get_providers(State(st)).await
}

#[derive(Deserialize)]
struct SyncQuery {
    exchange: Option<String>,
}

async fn sync_universe(State(st): State<AppState>, Query(q): Query<SyncQuery>) -> Result<Json<Value>, ApiError> {
    let exch = q.exchange.unwrap_or_else(|| "ALL".into());
    let active = st.active_provider.read().await.clone();
    let instruments = if active.eq_ignore_ascii_case("UPSTOX") {
        let resp = st.http
            .get(format!("{}/api/v1/upstox/universe?exchange={}", st.config.ml_service_url, exch))
            .send()
            .await
            .map_err(|e| ApiError::unavailable(format!("ML service Upstox universe error: {e}")))?;
        let body: Value = resp.json().await.map_err(|e| ApiError::unavailable(format!("Invalid Upstox universe JSON: {e}")))?;
        body["instruments"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|item| {
                Some(market::StockInstrument {
                    symbol: item["symbol"].as_str()?.to_string(),
                    company_name: item["company_name"].as_str().unwrap_or("").to_string(),
                    exchange: item["exchange"].as_str().unwrap_or("NSE").to_string(),
                    instrument_token: item["instrument_key"].as_str()?.to_string(),
                })
            })
            .collect()
    } else {
        market::fetch_universe(&st.http, &st.config, &active, &exch).await?
    };
    let mut synced = 0i64;
    for inst in &instruments {
        sqlx::query(
            "INSERT INTO stock_master (symbol, company_name, exchange, instrument_token, is_active, last_synced_at)
             VALUES ($1, $2, $3, $4, TRUE, NOW())
             ON CONFLICT (symbol, exchange) DO UPDATE SET company_name = EXCLUDED.company_name, instrument_token = EXCLUDED.instrument_token, last_synced_at = NOW()"
        )
        .bind(&inst.symbol)
        .bind(&inst.company_name)
        .bind(&inst.exchange)
        .bind(&inst.instrument_token)
        .execute(&st.db)
        .await?;
        synced += 1;
    }
    Ok(Json(json!({ "synced": synced, "exchange": exch })))
}

#[derive(Deserialize)]
struct StartScanReq {
    #[serde(rename = "patternId")]
    pattern_id: Uuid,
    timeframe: Option<String>,
    #[serde(rename = "exchangeScope")]
    exchange_scope: Option<String>,
    #[serde(rename = "minSimilarityThreshold")]
    min_similarity_threshold: Option<f64>,
}

async fn list_scans(State(st): State<AppState>, user: AuthUser) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query(
        "SELECT id, pattern_id, timeframe, exchange_scope, min_similarity_threshold, status, total_stocks, scanned_stocks, matched_stocks, high_similarity_matches, error_message, created_at, completed_at
         FROM scan_jobs WHERE user_id = $1 ORDER BY created_at DESC"
    )
    .bind(user.id)
    .fetch_all(&st.db)
    .await?;
    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "patternId": r.get::<Uuid, _>("pattern_id"),
        "timeframe": r.get::<String, _>("timeframe"),
        "exchangeScope": r.get::<String, _>("exchange_scope"),
        "minSimilarityThreshold": r.get::<f64, _>("min_similarity_threshold"),
        "status": r.get::<String, _>("status"),
        "totalStocks": r.get::<i32, _>("total_stocks"),
        "scannedStocks": r.get::<i32, _>("scanned_stocks"),
        "matchedStocks": r.get::<i32, _>("matched_stocks"),
        "highSimilarityMatches": r.get::<i32, _>("high_similarity_matches"),
        "errorMessage": r.get::<Option<String>, _>("error_message"),
        "createdAt": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
        "completedAt": r.get::<Option<chrono::DateTime<chrono::Utc>>, _>("completed_at"),
    })).collect()))
}

async fn start_scan(
    State(st): State<AppState>,
    user: AuthUser,
    Json(req): Json<StartScanReq>,
) -> Result<Json<Value>, ApiError> {
    let pat = sqlx::query("SELECT timeframe, status, active_model_version_id FROM reference_patterns WHERE id = $1 AND user_id = $2")
        .bind(req.pattern_id)
        .bind(user.id)
        .fetch_optional(&st.db)
        .await?
        .ok_or_else(|| ApiError::not_found("Pattern not found"))?;

    let status: String = pat.get("status");
    let mv_id: Option<Uuid> = pat.get("active_model_version_id");
    if status != "TRAINED" || mv_id.is_none() {
        return Err(ApiError::conflict("Pattern model has not completed training."));
    }

    let total: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM stock_master WHERE is_active = TRUE")
        .fetch_one(&st.db)
        .await?;
    if total == 0 {
        return Err(ApiError::unavailable("Stock universe is empty. Sync NSE/BSE universe from your configured provider first."));
    }

    let tf = req.timeframe.unwrap_or_else(|| pat.get("timeframe"));
    let scope = req.exchange_scope.unwrap_or_else(|| "NSE".into());
    let min_sim = req.min_similarity_threshold.unwrap_or(60.0);

    let row = sqlx::query(
        "INSERT INTO scan_jobs (user_id, pattern_id, model_version_id, timeframe, exchange_scope, min_similarity_threshold, status, total_stocks, started_at)
         VALUES ($1, $2, $3, $4, $5, $6, 'RUNNING', $7, NOW()) RETURNING id, created_at"
    )
    .bind(user.id)
    .bind(req.pattern_id)
    .bind(mv_id.unwrap())
    .bind(&tf)
    .bind(&scope)
    .bind(min_sim)
    .bind(total as i32)
    .fetch_one(&st.db)
    .await?;
    let job_id: Uuid = row.get("id");

    // Delegate actual OHLCV fetch + Siamese scoring to ml-service
    let ml_resp = st
        .http
        .post(format!("{}/api/v1/upstox/scan", st.config.ml_service_url))
        .header("X-ML-API-KEY", &st.config.ml_service_api_key)
        .json(&json!({
            "exchange": scope,
            "timeframe": tf,
            "limit": 100,
            "min_similarity": min_sim
        }))
        .send()
        .await;

    match ml_resp {
        Ok(resp) if resp.status().is_success() => {
            let body: Value = resp.json().await.map_err(|e| ApiError::internal(e.to_string()))?;
            let scanned = body["scanned_stocks"].as_i64().unwrap_or(0) as i32;
            let matched = body["matched_stocks"].as_i64().unwrap_or(0) as i32;
            let high_sim = body["high_similarity_matches"].as_i64().unwrap_or(0) as i32;

            sqlx::query("UPDATE scan_jobs SET status = 'COMPLETED', scanned_stocks = $1, matched_stocks = $2, high_similarity_matches = $3, completed_at = NOW() WHERE id = $4")
                .bind(scanned)
                .bind(matched)
                .bind(high_sim)
                .bind(job_id)
                .execute(&st.db)
                .await?;

            Ok(Json(json!({
                "id": job_id,
                "patternId": req.pattern_id,
                "timeframe": tf,
                "exchangeScope": scope,
                "minSimilarityThreshold": min_sim,
                "status": "COMPLETED",
                "totalStocks": total,
                "scannedStocks": scanned,
                "matchedStocks": matched,
                "highSimilarityMatches": high_sim,
                "results": body["results"],
                "createdAt": row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
            })))
        }
        Ok(resp) => {
            let msg = format!("ml-service scan returned HTTP {}", resp.status());
            sqlx::query("UPDATE scan_jobs SET status = 'FAILED', error_message = $1, completed_at = NOW() WHERE id = $2")
                .bind(&msg)
                .bind(job_id)
                .execute(&st.db)
                .await?;
            Err(ApiError::unavailable(msg))
        }
        Err(e) => {
            let msg = format!("ml-service unreachable: {e}");
            sqlx::query("UPDATE scan_jobs SET status = 'FAILED', error_message = $1, completed_at = NOW() WHERE id = $2")
                .bind(&msg)
                .bind(job_id)
                .execute(&st.db)
                .await?;
            Err(ApiError::unavailable(msg))
        }
    }
}

#[derive(Deserialize)]
struct ResultsQuery {
    #[serde(rename = "minSimilarity")]
    min_similarity: Option<f64>,
}

async fn get_scan_results(
    State(st): State<AppState>,
    Path(scan_id): Path<Uuid>,
    Query(q): Query<ResultsQuery>,
) -> Result<Json<Vec<Value>>, ApiError> {
    let min_sim = q.min_similarity.unwrap_or(70.0);
    let rows = sqlx::query(
        "SELECT r.id, r.scan_job_id, r.stock_id, s.symbol, s.company_name, s.exchange, r.current_price, r.volume_change_percent,
                r.overall_similarity, r.candlestick_similarity, r.price_structure_similarity, r.trend_similarity, r.volume_similarity,
                r.pattern_confidence, r.similarity_band, r.pattern_classification, r.timeframe, r.detected_at
         FROM scan_results r
         JOIN stock_master s ON s.id = r.stock_id
         WHERE r.scan_job_id = $1 AND r.overall_similarity >= $2
         ORDER BY r.overall_similarity DESC"
    )
    .bind(scan_id)
    .bind(min_sim)
    .fetch_all(&st.db)
    .await?;

    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "scanJobId": r.get::<Uuid, _>("scan_job_id"),
        "stockId": r.get::<Uuid, _>("stock_id"),
        "symbol": r.get::<String, _>("symbol"),
        "companyName": r.get::<String, _>("company_name"),
        "exchange": r.get::<String, _>("exchange"),
        "currentPrice": r.get::<sqlx::types::BigDecimal, _>("current_price"),
        "volumeChangePercent": r.get::<Option<f64>, _>("volume_change_percent"),
        "overallSimilarity": r.get::<f64, _>("overall_similarity"),
        "candlestickSimilarity": r.get::<f64, _>("candlestick_similarity"),
        "priceStructureSimilarity": r.get::<f64, _>("price_structure_similarity"),
        "trendSimilarity": r.get::<f64, _>("trend_similarity"),
        "volumeSimilarity": r.get::<f64, _>("volume_similarity"),
        "patternConfidence": r.get::<f64, _>("pattern_confidence"),
        "similarityBand": r.get::<String, _>("similarity_band"),
        "patternClassification": r.get::<String, _>("pattern_classification"),
        "timeframe": r.get::<String, _>("timeframe"),
        "detectedAt": r.get::<chrono::DateTime<chrono::Utc>, _>("detected_at"),
    })).collect()))
}

async fn export_csv(
    State(st): State<AppState>,
    Path(scan_id): Path<Uuid>,
    Query(q): Query<ResultsQuery>,
) -> Result<impl IntoResponse, ApiError> {
    let Json(items) = get_scan_results(State(st), Path(scan_id), Query(q)).await?;
    let mut csv = String::from("Symbol,Company,Exchange,Timeframe,CurrentPrice,OverallSimilarity,Band\n");
    for it in items {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            it["symbol"].as_str().unwrap_or(""),
            it["companyName"].as_str().unwrap_or(""),
            it["exchange"].as_str().unwrap_or(""),
            it["timeframe"].as_str().unwrap_or(""),
            it["currentPrice"],
            it["overallSimilarity"],
            it["similarityBand"].as_str().unwrap_or("")
        ));
    }
    Ok(([(header::CONTENT_TYPE, "text/csv".to_string())], csv))
}

async fn list_backtests(State(st): State<AppState>, user: AuthUser) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query("SELECT id, pattern_id, timeframe, benchmark_symbol, total_detections, avg_return_1d, avg_return_3d, avg_return_5d, avg_return_10d, avg_mfe, avg_mae, win_rate_5d, false_positive_rate, detailed_trades, created_at FROM backtest_results WHERE user_id = $1 ORDER BY created_at DESC")
        .bind(user.id)
        .fetch_all(&st.db)
        .await?;
    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "patternId": r.get::<Uuid, _>("pattern_id"),
        "timeframe": r.get::<String, _>("timeframe"),
        "benchmarkSymbol": r.get::<String, _>("benchmark_symbol"),
        "totalDetections": r.get::<i32, _>("total_detections"),
        "avgReturn1d": r.get::<Option<f64>, _>("avg_return_1d"),
        "avgReturn3d": r.get::<Option<f64>, _>("avg_return_3d"),
        "avgReturn5d": r.get::<Option<f64>, _>("avg_return_5d"),
        "avgReturn10d": r.get::<Option<f64>, _>("avg_return_10d"),
        "avgMfe": r.get::<Option<f64>, _>("avg_mfe"),
        "avgMae": r.get::<Option<f64>, _>("avg_mae"),
        "winRate5d": r.get::<Option<f64>, _>("win_rate_5d"),
        "falsePositiveRate": r.get::<Option<f64>, _>("false_positive_rate"),
        "detailedTrades": r.get::<Option<Value>, _>("detailed_trades"),
        "createdAt": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })).collect()))
}

#[derive(Deserialize)]
struct BacktestReq {
    #[serde(rename = "patternId")]
    pattern_id: Uuid,
    timeframe: Option<String>,
    #[serde(rename = "benchmarkSymbol")]
    benchmark_symbol: Option<String>,
    #[serde(rename = "minSimilarityThreshold")]
    min_similarity_threshold: Option<f64>,
    #[serde(rename = "transactionCostBps")]
    transaction_cost_bps: Option<f64>,
    #[serde(rename = "slippageBps")]
    slippage_bps: Option<f64>,
}

async fn run_backtest(
    State(st): State<AppState>,
    user: AuthUser,
    Json(req): Json<BacktestReq>,
) -> Result<Json<Value>, ApiError> {
    let tf = req.timeframe.unwrap_or_else(|| "1d".into());
    let bench = req.benchmark_symbol.unwrap_or_else(|| "^NSEI".into());
    let min_sim = req.min_similarity_threshold.unwrap_or(60.0);
    let cost_bps = req.transaction_cost_bps.unwrap_or(10.0);
    let slip_bps = req.slippage_bps.unwrap_or(5.0);

    let ml_resp = st
        .http
        .post(format!(
            "{}/api/v1/prebreakout/backtest?min_readiness={}&transaction_cost_bps={}&slippage_bps={}",
            st.config.ml_service_url, min_sim, cost_bps, slip_bps
        ))
        .header("X-ML-API-KEY", &st.config.ml_service_api_key)
        .send()
        .await
        .map_err(|e| ApiError::unavailable(format!("ml-service unreachable for backtest: {e}")))?
        .json::<Value>()
        .await
        .map_err(|e| ApiError::internal(format!("Invalid backtest response from ml-service: {e}")))?;

    let total = ml_resp["total_signals"].as_i64().unwrap_or(0) as i32;
    let r1 = ml_resp["avg_return_1d"].as_f64();
    let r3 = ml_resp["avg_return_3d"].as_f64();
    let r5 = ml_resp["avg_return_5d"].as_f64();
    let r10 = ml_resp["avg_return_10d"].as_f64();
    let mfe = ml_resp["avg_mfe"].as_f64();
    let mae = ml_resp["avg_mae"].as_f64();
    let win5 = ml_resp["win_rate_5d"].as_f64();
    let fp = ml_resp["false_positive_rate"].as_f64();
    let trades = ml_resp["trades"].clone();

    let row = sqlx::query(
        "INSERT INTO backtest_results (user_id, pattern_id, timeframe, benchmark_symbol, min_similarity_threshold, transaction_cost_bps, slippage_bps, total_detections, avg_return_1d, avg_return_3d, avg_return_5d, avg_return_10d, avg_mfe, avg_mae, win_rate_5d, false_positive_rate, detailed_trades)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17) RETURNING id, created_at"
    )
    .bind(user.id)
    .bind(req.pattern_id)
    .bind(&tf)
    .bind(&bench)
    .bind(min_sim)
    .bind(cost_bps)
    .bind(slip_bps)
    .bind(total)
    .bind(r1)
    .bind(r3)
    .bind(r5)
    .bind(r10)
    .bind(mfe)
    .bind(mae)
    .bind(win5)
    .bind(fp)
    .bind(&trades)
    .fetch_one(&st.db)
    .await?;

    Ok(Json(json!({
        "id": row.get::<Uuid, _>("id"),
        "patternId": req.pattern_id,
        "timeframe": tf,
        "benchmarkSymbol": bench,
        "totalDetections": total,
        "avgReturn1d": r1,
        "avgReturn3d": r3,
        "avgReturn5d": r5,
        "avgReturn10d": r10,
        "avgMfe": mfe,
        "avgMae": mae,
        "winRate5d": win5,
        "falsePositiveRate": fp,
        "detailedTrades": trades,
        "createdAt": row.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })))
}

async fn list_alerts(State(st): State<AppState>, user: AuthUser) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query("SELECT id, pattern_id, timeframe, min_similarity, channel, enabled FROM alert_configurations WHERE user_id = $1 ORDER BY created_at DESC")
        .bind(user.id)
        .fetch_all(&st.db)
        .await?;
    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "patternId": r.get::<Uuid, _>("pattern_id"),
        "timeframe": r.get::<String, _>("timeframe"),
        "minSimilarity": r.get::<f64, _>("min_similarity"),
        "channel": r.get::<String, _>("channel"),
        "enabled": r.get::<bool, _>("enabled"),
    })).collect()))
}

async fn create_alert(State(st): State<AppState>, user: AuthUser, Json(body): Json<Value>) -> Result<Json<Value>, ApiError> {
    let pat_id = Uuid::parse_str(body["patternId"].as_str().unwrap_or("")).map_err(|_| ApiError::bad_request("Invalid patternId"))?;
    let tf = body["timeframe"].as_str().unwrap_or("1d");
    let min_sim = body["minSimilarity"].as_f64().unwrap_or(80.0);
    let row = sqlx::query("INSERT INTO alert_configurations (user_id, pattern_id, timeframe, min_similarity) VALUES ($1, $2, $3, $4) RETURNING id")
        .bind(user.id)
        .bind(pat_id)
        .bind(tf)
        .bind(min_sim)
        .fetch_one(&st.db)
        .await?;
    Ok(Json(json!({ "id": row.get::<Uuid, _>("id"), "patternId": pat_id, "timeframe": tf, "minSimilarity": min_sim })))
}

async fn list_notifications(State(st): State<AppState>, user: AuthUser) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query(
        "SELECT n.id, n.message, n.is_read, n.created_at FROM alert_notifications n
         JOIN alert_configurations c ON c.id = n.alert_config_id
         WHERE c.user_id = $1 ORDER BY n.created_at DESC LIMIT 50"
    )
    .bind(user.id)
    .fetch_all(&st.db)
    .await?;
    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<Uuid, _>("id"),
        "message": r.get::<String, _>("message"),
        "read": r.get::<bool, _>("is_read"),
        "createdAt": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })).collect()))
}

async fn list_audit_logs(State(st): State<AppState>) -> Result<Json<Vec<Value>>, ApiError> {
    let rows = sqlx::query("SELECT id, username, action, entity_type, entity_id, created_at FROM audit_logs ORDER BY created_at DESC LIMIT 100")
        .fetch_all(&st.db)
        .await?;
    Ok(Json(rows.into_iter().map(|r| json!({
        "id": r.get::<i64, _>("id"),
        "username": r.get::<Option<String>, _>("username"),
        "action": r.get::<String, _>("action"),
        "entityType": r.get::<Option<String>, _>("entity_type"),
        "entityId": r.get::<Option<String>, _>("entity_id"),
        "createdAt": r.get::<chrono::DateTime<chrono::Utc>, _>("created_at"),
    })).collect()))
}
