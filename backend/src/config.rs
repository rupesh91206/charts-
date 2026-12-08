use std::env;

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub port: u16,
    pub database_url: String,
    pub jwt_secret: String,
    pub ml_service_url: String,
    pub ml_service_api_key: String,
    pub upload_dir: String,
    pub default_provider: String,
    pub kite_api_key: String,
    pub kite_access_token: String,
    pub upstox_access_token: String,
    pub angel_api_key: String,
    pub angel_jwt_token: String,
}

impl AppConfig {
    pub fn from_env() -> Self {
        let _ = dotenvy::dotenv();
        let _ = dotenvy::from_filename("../.env");

        let db_url = env::var("DATABASE_URL").unwrap_or_else(|_| {
            let user = env::var("POSTGRES_USER").unwrap_or_else(|_| "charts_user".into());
            let pass = env::var("POSTGRES_PASSWORD").unwrap_or_else(|_| "rupesh".into());
            let db = env::var("POSTGRES_DB").unwrap_or_else(|_| "charts_ai".into());
            format!("postgres://{user}:{pass}@localhost:5432/{db}")
        });

        let jwt_secret = env::var("JWT_SECRET")
            .expect("FATAL: JWT_SECRET environment variable must be set");
        if jwt_secret.len() < 32 {
            panic!("FATAL: JWT_SECRET must be at least 32 characters long");
        }
        let ml_service_api_key = env::var("ML_SERVICE_API_KEY")
            .expect("FATAL: ML_SERVICE_API_KEY environment variable must be set");

        Self {
            port: env::var("RUST_PORT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8080),
            database_url: db_url,
            jwt_secret,
            ml_service_url: env::var("ML_SERVICE_URL").unwrap_or_else(|_| "http://localhost:8001".into()),
            ml_service_api_key,
            upload_dir: env::var("UPLOAD_DIR").unwrap_or_else(|_| "./data/uploads".into()),
            default_provider: env::var("MARKET_DATA_DEFAULT_PROVIDER")
                .unwrap_or_else(|_| "KITE_CONNECT".into()),
            kite_api_key: env::var("KITE_API_KEY").unwrap_or_default(),
            kite_access_token: env::var("KITE_ACCESS_TOKEN").unwrap_or_default(),
            upstox_access_token: env::var("UPSTOX_ACCESS_TOKEN").unwrap_or_default(),
            angel_api_key: env::var("ANGEL_API_KEY").unwrap_or_default(),
            angel_jwt_token: env::var("ANGEL_JWT_TOKEN").unwrap_or_default(),
        }
    }
}
