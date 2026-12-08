use sqlx::PgPool;
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::config::AppConfig;

#[derive(Clone)]
pub struct AppState {
    pub db: PgPool,
    pub config: AppConfig,
    pub http: reqwest::Client,
    pub active_provider: Arc<RwLock<String>>,
}
