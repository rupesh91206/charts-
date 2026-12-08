use serde::Serialize;

use crate::config::AppConfig;
use crate::error::ApiError;

#[derive(Debug, Clone, Serialize)]
pub struct StockInstrument {
    pub symbol: String,
    pub company_name: String,
    pub exchange: String,
    pub instrument_token: String,
}

#[derive(Debug, Serialize)]
pub struct ProviderStatus {
    pub name: String,
    pub configured: bool,
    pub active: bool,
}

pub fn list_providers(cfg: &AppConfig, active: &str) -> Vec<ProviderStatus> {
    vec![
        ProviderStatus {
            name: "KITE_CONNECT".into(),
            configured: !cfg.kite_api_key.is_empty() && !cfg.kite_access_token.is_empty(),
            active: active.eq_ignore_ascii_case("KITE_CONNECT"),
        },
        ProviderStatus {
            name: "UPSTOX".into(),
            configured: !cfg.upstox_access_token.is_empty(),
            active: active.eq_ignore_ascii_case("UPSTOX"),
        },
        ProviderStatus {
            name: "ANGEL_ONE".into(),
            configured: !cfg.angel_api_key.is_empty() && !cfg.angel_jwt_token.is_empty(),
            active: active.eq_ignore_ascii_case("ANGEL_ONE"),
        },
    ]
}

pub async fn fetch_universe(
    http: &reqwest::Client,
    cfg: &AppConfig,
    provider: &str,
    exchange_filter: &str,
) -> Result<Vec<StockInstrument>, ApiError> {
    match provider.to_uppercase().as_str() {
        "KITE_CONNECT" => {
            if cfg.kite_api_key.is_empty() || cfg.kite_access_token.is_empty() {
                return Err(ApiError::unavailable(
                    "Kite Connect credentials (KITE_API_KEY / KITE_ACCESS_TOKEN) are not configured.",
                ));
            }
            let csv = http
                .get("https://api.kite.trade/instruments")
                .header("X-Kite-Version", "3")
                .header("Authorization", format!("token {}:{}", cfg.kite_api_key, cfg.kite_access_token))
                .send()
                .await
                .map_err(|e| ApiError::unavailable(format!("Kite Connect request failed: {e}")))?
                .text()
                .await
                .map_err(|e| ApiError::unavailable(format!("Kite Connect read failed: {e}")))?;

            let mut out = Vec::new();
            for line in csv.lines().skip(1) {
                let cols: Vec<&str> = line.split(',').collect();
                if cols.len() < 12 {
                    continue;
                }
                let token = cols[0].trim_matches('"').trim();
                let symbol = cols[2].trim_matches('"').trim();
                let name = cols[3].trim_matches('"').trim();
                let segment = cols[9].trim_matches('"').trim();
                let exchange = cols[11].trim_matches('"').trim();
                if (exchange != "NSE" && exchange != "BSE") || (segment != "NSE" && segment != "BSE") {
                    continue;
                }
                if !exchange_filter.eq_ignore_ascii_case("ALL") && !exchange.eq_ignore_ascii_case(exchange_filter) {
                    continue;
                }
                out.push(StockInstrument {
                    symbol: symbol.to_string(),
                    company_name: if name.is_empty() { symbol.to_string() } else { name.to_string() },
                    exchange: exchange.to_string(),
                    instrument_token: token.to_string(),
                });
            }
            Ok(out)
        }
        "ANGEL_ONE" => {
            if cfg.angel_api_key.is_empty() || cfg.angel_jwt_token.is_empty() {
                return Err(ApiError::unavailable(
                    "Angel One SmartAPI credentials (ANGEL_API_KEY / ANGEL_JWT_TOKEN) are not configured.",
                ));
            }
            let arr: serde_json::Value = http
                .get("https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json")
                .send()
                .await
                .map_err(|e| ApiError::unavailable(format!("Angel One Scrip Master failed: {e}")))?
                .json()
                .await
                .map_err(|e| ApiError::unavailable(format!("Angel One JSON parse failed: {e}")))?;

            let mut out = Vec::new();
            if let Some(items) = arr.as_array() {
                for item in items {
                    let exch = item["exch_seg"].as_str().unwrap_or("");
                    if exch != "NSE" && exch != "BSE" {
                        continue;
                    }
                    if !exchange_filter.eq_ignore_ascii_case("ALL") && !exch.eq_ignore_ascii_case(exchange_filter) {
                        continue;
                    }
                    let sym = item["symbol"].as_str().unwrap_or("");
                    if exch == "NSE" && !sym.ends_with("-EQ") {
                        continue;
                    }
                    let clean = sym.trim_end_matches("-EQ").to_string();
                    out.push(StockInstrument {
                        symbol: clean.clone(),
                        company_name: item["name"].as_str().unwrap_or(&clean).to_string(),
                        exchange: exch.to_string(),
                        instrument_token: item["token"].as_str().unwrap_or("").to_string(),
                    });
                }
            }
            Ok(out)
        }
        "UPSTOX" => {
            if cfg.upstox_access_token.is_empty() {
                return Err(ApiError::unavailable("Upstox access token (UPSTOX_ACCESS_TOKEN) is not configured."));
            }
            Err(ApiError::unavailable("Upstox universe sync requires BOD JSON import or Kite/Angel master."))
        }
        other => Err(ApiError::bad_request(format!("Unknown provider: {other}"))),
    }
}
