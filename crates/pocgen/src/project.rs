//! Foundry (`forge test`) execution runner with:
//! 1. Automatic loopback `NO_PROXY` isolation (`127.0.0.1,localhost`).
//! 2. Authenticated fork proxy via temporary local `anvil --fork-header` when
//!    `BLOCKMACHINE_API_KEY` is present (since `forge test` itself has no `--fork-header` flag).

use std::io::ErrorKind;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use loom_fuzz_oracle::PocFork;

use crate::synth::PocgenError;

struct AnvilProxyGuard {
    child: Child,
}

impl Drop for AnvilProxyGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Runs `forge test` inside `project_dir`.
///
/// - Returns the summary tail lines on exit code `0`.
/// - Returns [`PocgenError::ForgeUnavailable`] if `forge` is not on `PATH`.
/// - Returns [`PocgenError::ForgeFailed`] with combined stdout/stderr on failure.
/// - Always ensures `127.0.0.1,localhost` are excluded from HTTP proxying (`NO_PROXY`).
/// - When `fork == true` and `BLOCKMACHINE_API_KEY` is non-empty (and the target RPC is not
///   already loopback), automatically spawns a temporary local `anvil` fork proxy passing
///   `--fork-header "Authorization: Bearer $BLOCKMACHINE_API_KEY"` and points `forge test` at it.
pub fn forge_test(
    project_dir: &Path,
    fork: bool,
    fork_cfg: Option<&PocFork>,
) -> Result<String, PocgenError> {
    let no_proxy = merged_no_proxy();
    let mut _anvil_guard: Option<AnvilProxyGuard> = None;

    let mut cmd = Command::new("forge");
    cmd.arg("test").arg("-vv").current_dir(project_dir);
    cmd.env("NO_PROXY", &no_proxy);
    cmd.env("no_proxy", &no_proxy);

    if fork {
        let rpc = fork_cfg
            .map(|f| f.rpc_url.clone())
            .or_else(|| std::env::var("BLOCKMACHINE_RPC_URL").ok())
            .unwrap_or_else(|| "https://rpc-eth.blockmachine.io".to_string());
        let block = fork_cfg.and_then(|f| (f.block_number > 0).then_some(f.block_number));
        let api_key = std::env::var("BLOCKMACHINE_API_KEY")
            .ok()
            .filter(|k| !k.trim().is_empty());

        if let (Some(key), false) = (api_key, is_loopback_url(&rpc)) {
            let (local_url, guard) = spawn_anvil_fork_proxy(&rpc, block, &key, &no_proxy)?;
            _anvil_guard = Some(guard);
            cmd.args(["--fork-url", &local_url]);
        } else {
            cmd.args(["--fork-url", &rpc]);
            if let Some(b) = block {
                cmd.args(["--fork-block-number", &b.to_string()]);
            }
        }
    }

    let output = cmd.output().map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            PocgenError::ForgeUnavailable(e)
        } else {
            PocgenError::Io(e)
        }
    })?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = format!("{stdout}{stderr}");

    if !output.status.success() {
        return Err(PocgenError::ForgeFailed { output: combined });
    }

    let tail: Vec<&str> = combined.lines().filter(|l| !l.trim().is_empty()).collect();
    Ok(tail
        .iter()
        .rev()
        .take(8)
        .rev()
        .copied()
        .collect::<Vec<_>>()
        .join("\n"))
}

fn spawn_anvil_fork_proxy(
    rpc_url: &str,
    block: Option<u64>,
    api_key: &str,
    no_proxy: &str,
) -> Result<(String, AnvilProxyGuard), PocgenError> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(PocgenError::Io)?;
    let port = listener.local_addr().map_err(PocgenError::Io)?.port();
    drop(listener);

    let mut anvil = Command::new("anvil");
    anvil
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--fork-url",
            rpc_url,
            "--fork-header",
            &format!("Authorization: Bearer {api_key}"),
            "--silent",
        ])
        .env("NO_PROXY", no_proxy)
        .env("no_proxy", no_proxy)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    if let Some(b) = block {
        anvil.args(["--fork-block-number", &b.to_string()]);
    }

    let child = anvil.spawn().map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            PocgenError::ForgeUnavailable(e)
        } else {
            PocgenError::Io(e)
        }
    })?;

    let mut guard = AnvilProxyGuard { child };
    let addr = format!("127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(15);

    loop {
        if TcpStream::connect_timeout(
            &addr.parse().expect("valid loopback socket addr"),
            Duration::from_millis(100),
        )
        .is_ok()
        {
            return Ok((format!("http://{addr}"), guard));
        }
        if let Ok(Some(status)) = guard.child.try_wait() {
            let mut err_buf = String::new();
            if let Some(mut stderr) = guard.child.stderr.take() {
                use std::io::Read as _;
                let _ = stderr.read_to_string(&mut err_buf);
            }
            return Err(PocgenError::ForgeFailed {
                output: format!("anvil fork proxy exited early ({status}): {err_buf}"),
            });
        }
        if Instant::now() >= deadline {
            return Err(PocgenError::ForgeFailed {
                output: format!("timed out waiting for local anvil fork proxy on {addr}"),
            });
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn is_loopback_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.contains("://127.0.0.1") || lower.contains("://localhost") || lower.contains("://[::1]")
}

/// Returns a `NO_PROXY` string guaranteed to include `127.0.0.1` and `localhost`.
pub(crate) fn merged_no_proxy() -> String {
    let existing = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default();
    let mut parts: Vec<String> = existing
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    for required in ["127.0.0.1", "localhost"] {
        if !parts.iter().any(|p| p.eq_ignore_ascii_case(required)) {
            parts.push(required.to_string());
        }
    }
    parts.join(",")
}
