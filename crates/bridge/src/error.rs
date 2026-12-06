//! Typed error surface for `loom-fuzz-bridge`.

use std::fmt;

#[derive(Debug)]
pub enum BridgeError {
    Io { path: String, detail: String },
    InvalidHex(String),
    BytecodeDecode(String),
    ShardDecode(String),
    ExactBuild(String),
    SemanticAnalysis(String),
    Manifest(String),
    LoomQl(String),
    InvalidPack(String),
    InvalidLink { from: u32, to: u32, count: usize },
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, detail } => write!(f, "I/O error for {path}: {detail}"),
            Self::InvalidHex(msg) => write!(f, "invalid hex: {msg}"),
            Self::BytecodeDecode(msg) => write!(f, "bytecode decode error: {msg}"),
            Self::ShardDecode(msg) => write!(f, "LOOMEP shard decode error: {msg}"),
            Self::ExactBuild(msg) => write!(f, "exact CFG build failed: {msg}"),
            Self::SemanticAnalysis(msg) => write!(f, "semantic EP analysis failed: {msg}"),
            Self::Manifest(msg) => write!(f, "invalid deployment manifest: {msg}"),
            Self::LoomQl(msg) => write!(f, "LoomQL error: {msg}"),
            Self::InvalidPack(msg) => write!(f, "invalid LoomQL pack: {msg}"),
            Self::InvalidLink { from, to, count } => write!(
                f,
                "invalid contract link ({from} -> {to}) for bundle with {count} contracts"
            ),
        }
    }
}

impl std::error::Error for BridgeError {}
