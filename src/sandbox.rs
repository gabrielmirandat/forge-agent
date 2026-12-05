//! Isolamento com bubblewrap (namespaces do kernel, sem daemon, ~2ms por comando).
//!
//! Dentro do sandbox:
//!   /usr, /etc            somente-leitura
//!   $HOME                 falso e persistente (~/.local/share/forge/home)
//!   toolchains            ~/.cargo/bin, ~/.rustup, ... somente-leitura
//!   <escopo>              o projeto, leitura+escrita (subagentes RO: overlay descartável)
//!   resto de ~/repos, ~/.ssh, ~/.config, tokens: não existem
//!   pid/ipc/uts           isolados; rede opcional; GPU opcional

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::config::{data_dir, expand, home, SandboxCfg};

#[derive(Clone)]
pub struct Sandbox {
    pub scope: PathBuf,
    workspace: PathBuf,
    fake_home: PathBuf,
    shim_bin: PathBuf,
    ro_binds: Vec<PathBuf>,
    network: bool,
    gpu: bool,
    pub default_timeout: u64,
}

impl Sandbox {
    pub fn new(scope: PathBuf, workspace: PathBuf, cfg: &SandboxCfg) -> Self {
        let fake_home = data_dir().join("home");
        let _ = std::fs::create_dir_all(&fake_home);
        // `python` -> python3 (o Ubuntu só tem python3; modelos chamam `python`).
        let shim_bin = data_dir().join("bin");
        let _ = std::fs::create_dir_all(&shim_bin);
        if !Path::new("/usr/bin/python").exists() && Path::new("/usr/bin/python3").exists() {
            let _ = std::os::unix::fs::symlink("/usr/bin/python3", shim_bin.join("python"));
        }
        Sandbox {
            scope,
            workspace,
            fake_home,
            shim_bin,
            ro_binds: cfg.ro_binds.iter().map(|p| expand(p)).filter(|p| p.exists()).collect(),
            network: cfg.network,
            gpu: cfg.gpu,
            default_timeout: cfg.timeout_secs,
        }
    }

    fn args(&self, cwd: &Path, readonly: bool) -> Vec<String> {
        let h = home();
        let hs = h.to_string_lossy().to_string();
        let mut a: Vec<String> = Vec::with_capacity(96);
        let mut push = |xs: &[&str]| a.extend(xs.iter().map(|s| s.to_string()));
        push(&["--die-with-parent", "--new-session", "--unshare-all", "--hostname", "forge"]);
        if self.network {
            push(&["--share-net"]);
        }
        push(&[
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--ro-bind", "/etc", "/etc",
            // /etc/resolv.conf aponta para cá no systemd-resolved
            "--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
        ]);
        if self.gpu {
            for d in ["nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia-modeset", "nvidia0", "nvidia1", "dri"] {
                let p = format!("/dev/{d}");
                push(&["--dev-bind-try", &p, &p]);
            }
        }
        let fh = self.fake_home.to_string_lossy().to_string();
        push(&["--bind", &fh, &hs]);
        for p in &self.ro_binds {
            let s = p.to_string_lossy().to_string();
            push(&["--ro-bind-try", &s, &s]);
        }
        // Outros projetos não aparecem: ~/repos vira um tmpfs vazio e só o
        // projeto atual é montado dentro dele.
        if self.scope != self.workspace {
            let ws = self.workspace.to_string_lossy().to_string();
            push(&["--tmpfs", &ws]);
        }
        let shim = self.shim_bin.to_string_lossy().to_string();
        push(&["--ro-bind", &shim, "/forge-bin"]);
        let scope = self.scope.to_string_lossy().to_string();
        if readonly {
            // Overlay em tmpfs: o agente pode compilar e rodar testes, mas
            // toda escrita some quando o comando termina. O host não muda.
            push(&["--overlay-src", &scope, "--tmp-overlay", &scope]);
        } else {
            push(&["--bind", &scope, &scope]);
        }
        let cwd = cwd.to_string_lossy().to_string();
        push(&["--chdir", &cwd]);

        let path = format!(
            "{hs}/.cargo/bin:{hs}/.local/bin:{hs}/go/bin:/usr/local/go/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/bin:/forge-bin"
        );
        push(&["--clearenv"]);
        let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
        for (k, v) in [
            ("PATH", path.as_str()),
            ("HOME", hs.as_str()),
            ("USER", user.as_str()),
            ("LANG", "C.UTF-8"),
            ("TERM", "dumb"),
            ("NO_COLOR", "1"),
            ("CARGO_TERM_COLOR", "never"),
            ("GIT_PAGER", "cat"),
            ("PAGER", "cat"),
            ("FORGE_SANDBOX", "1"),
        ] {
            push(&["--setenv", k, v]);
        }
        if h.join(".rustup").exists() {
            let r = format!("{hs}/.rustup");
            push(&["--setenv", "RUSTUP_HOME", &r]);
        }
        a
    }

    /// Roda `cmd` no bash do sandbox. Retorna saída (stdout+stderr intercalados) já truncada.
    pub async fn run(&self, cmd: &str, cwd: &Path, readonly: bool, timeout: Option<u64>, limit: usize) -> String {
        let secs = timeout.unwrap_or(self.default_timeout).clamp(1, 1800);
        let mut c = Command::new("bwrap");
        c.args(self.args(cwd, readonly))
            .arg("bash")
            .arg("-c")
            .arg(format!("exec 2>&1 </dev/null\n{cmd}"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = match c.spawn() {
            Ok(ch) => ch,
            Err(e) => return format!("erro ao iniciar bwrap: {e}"),
        };
        let mut out = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        let work = async {
            let mut buf = Vec::new();
            let mut ebuf = Vec::new();
            // Limite duro de memória: 8 MB de saída.
            let mut o = (&mut out).take(8 << 20);
            let mut e = (&mut err).take(1 << 20);
            let _ = tokio::join!(o.read_to_end(&mut buf), e.read_to_end(&mut ebuf));
            let status = child.wait().await;
            (buf, ebuf, status)
        };
        match tokio::time::timeout(Duration::from_secs(secs), work).await {
            Ok((buf, ebuf, status)) => {
                let mut s = String::from_utf8_lossy(&buf).to_string();
                if !ebuf.is_empty() {
                    s.push_str(&String::from_utf8_lossy(&ebuf));
                }
                let code = status.ok().and_then(|s| s.code()).unwrap_or(-1);
                let mut s = clip(&s, limit);
                if code != 0 {
                    s.push_str(&format!("\n[exit {code}]"));
                } else if s.trim().is_empty() {
                    s = "[ok, sem saída]".into();
                }
                s
            }
            Err(_) => format!("[timeout após {secs}s: processo encerrado]"),
        }
    }
}

/// Mantém começo e fim (onde costumam estar o comando e o erro).
pub fn clip(s: &str, limit: usize) -> String {
    if s.len() <= limit {
        return s.to_string();
    }
    let head = limit * 2 / 5;
    let tail = limit - head;
    let mut h = head;
    while !s.is_char_boundary(h) {
        h -= 1;
    }
    let mut t = s.len() - tail;
    while !s.is_char_boundary(t) {
        t += 1;
    }
    format!("{}\n\n[… {} bytes omitidos …]\n\n{}", &s[..h], t - h, &s[t..])
}
