use thiserror::Error;

/// Unified error type shared across all NextVC crates.
#[derive(Debug, Error)]
pub enum NextVCError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid model: {0}")]
    InvalidModel(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Inference error: {0}")]
    Inference(String),

    #[error("Audio error: {0}")]
    Audio(String),

    #[error("Virtual microphone error: {0}")]
    VirtualMic(String),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Invalid input: {0}")]
    InvalidInput(String),
}

/// Convenience result alias for NextVC operations.
pub type Result<T> = std::result::Result<T, NextVCError>;
