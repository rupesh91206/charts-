mod auth;
mod config;
mod error;
mod market;
mod routes;
mod state;

use sqlx::postgres::PgPoolOptions;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::RwLock;
use tower_http::cors::{Any, CorsLayer};

use crate::{config::AppConfig, routes::build_router, state::AppState};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let cfg = AppConfig::from_env();

    let pool = PgPoolOptions::new()
        .max_connections(10)
        .connect(&cfg.database_url)
        .await
        .expect("Failed to connect to PostgreSQL");

    let state = AppState {
        db: pool,
        active_provider: Arc::new(RwLock::new(cfg.default_provider.clone())),
        config: cfg.clone(),
        http: reqwest::Client::new(),
    };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = build_router(state).layer(cors);
    let addr = SocketAddr::from(([0, 0, 0, 0], cfg.port));
    tracing::info!("Rust Axum + SQLx backend listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
