use numi_tokenizer::trainer::UnigramTrainingConfig;

#[test]
fn unigram_training_configuration_has_valid_defaults() {
    let config = UnigramTrainingConfig::default();
    assert!(config.validate().is_ok());
    assert_eq!(config.vocab_size, 32_000);
}

#[test]
fn rejects_invalid_unigram_training_configuration() {
    let config = UnigramTrainingConfig {
        vocab_size: 64,
        ..UnigramTrainingConfig::default()
    };
    assert!(config.validate().is_err());
}
