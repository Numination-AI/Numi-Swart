use std::error::Error;

use numi_swart::config::AppConfig;

#[cfg(feature = "api")]
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let config_path = std::env::var("NUMI_CONFIG")
        .unwrap_or_else(|_| "config/default.json".to_owned());
    let config = AppConfig::load(&config_path)?;

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(
            config.app.log_level.clone(),
        ))
        .init();

    let host = std::env::var("NUMI_HOST").unwrap_or(config.api.host.clone());
    let port = std::env::var("NUMI_PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(config.api.port);
    let address = format!("{host}:{port}");

    let listener = tokio::net::TcpListener::bind(&address).await?;
    tracing::info!(%address, "Numi-Swart API listening");

    axum::serve(listener, numi_swart::api::router(config)).await?;
    Ok(())
}

#[cfg(not(feature = "api"))]
fn main() {
    eprintln!("The API is disabled. Rebuild with the api feature to run the server.");
}
