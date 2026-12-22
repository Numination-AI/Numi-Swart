use numi_swart::config::AppConfig;

#[test]
fn default_configuration_loads_and_validates() {
    let config = AppConfig::load("config/default.json").expect("valid default config");
    assert_eq!(config.model.provider, "local");
    assert_eq!(config.model.repository, "local-checkpoint");
    assert_eq!(config.tokenizer.tokenizer_type, "unigram");
    assert_eq!(config.api.port, 9765);
}
