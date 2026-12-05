//! Ferramentas nativas. Poucas e com descrições curtas: cada token de schema
//! é pago em todo request, e modelos locais erram mais com muitas opções.

use anyhow::{anyhow, bail, Result};
use ignore::{overrides::OverrideBuilder, WalkBuilder, WalkState};
use regex::RegexBuilder;
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::sandbox::{clip, Sandbox};

#[derive(Clone)]
pub struct ToolCtx {
    pub scope: PathBuf,
    pub cwd: PathBuf,
    pub sandbox: Sandbox,
    pub readonly: bool,
    pub limit: usize,
    pub http: reqwest::Client,
}

pub const READ_ONLY_TOOLS: &[&str] = &["read", "glob", "grep", "fetch", "skill", "task"];

pub fn spec(name: &str) -> Option<Value> {
    let (desc, params) = match name {
        "read" => (
            "Read a text file (numbered lines) or list a directory.",
            json!({"path": {"type": "string"}, "offset": {"type": "integer", "description": "first line, 1-based"}, "limit": {"type": "integer", "description": "max lines (default 2000)"}}),
        ),
        "write" => (
            "Create or overwrite a file with the full content. Creates parent dirs.",
            json!({"path": {"type": "string"}, "content": {"type": "string"}}),
        ),
        "edit" => (
            "Replace exact text in a file. old_string must match exactly (whitespace included) and be unique unless replace_all=true. Read the file first.",
            json!({"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}),
        ),
        "glob" => (
            "Find files by glob (e.g. \"**/*.rs\", \"src/*.ts\"). Respects .gitignore.",
            json!({"pattern": {"type": "string"}, "path": {"type": "string", "description": "dir to search (default: cwd)"}}),
        ),
        "grep" => (
            "Search file contents with a regex. Returns path:line: text. Respects .gitignore.",
            json!({"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string", "description": "file filter, e.g. \"*.py\""}, "ignore_case": {"type": "boolean"}}),
        ),
        "bash" => (
            "Run a bash command in the project sandbox (cwd = project). Use for builds, tests, git, package managers. Each call is a fresh shell.",
            json!({"command": {"type": "string"}, "timeout": {"type": "integer", "description": "seconds (default 180)"}}),
        ),
        "fetch" => (
            "HTTP GET a URL and return its text (HTML stripped). For docs and APIs.",
            json!({"url": {"type": "string"}}),
        ),
        _ => return None,
    };
    let required: Vec<&str> = match name {
        "read" | "write" | "edit" => {
            if name == "read" { vec!["path"] } else if name == "write" { vec!["path", "content"] } else { vec!["path", "old_string", "new_string"] }
        }
        "glob" | "grep" => vec!["pattern"],
        "bash" => vec!["command"],
        "fetch" => vec!["url"],
        _ => vec![],
    };
    Some(func(name, desc, params, &required))
}

pub fn func(name: &str, desc: &str, props: Value, required: &[&str]) -> Value {
    json!({"type": "function", "function": {"name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}})
}

/// Resolve um caminho do modelo e garante que fica dentro do escopo,
/// inclusive seguindo symlinks (não dá para escapar com `ln -s /`).
pub fn resolve(ctx: &ToolCtx, p: &str) -> Result<PathBuf> {
    let p = p.trim();
    let raw = if let Some(rest) = p.strip_prefix("~/") {
        crate::config::home().join(rest)
    } else {
        PathBuf::from(p)
    };
    let joined = if raw.is_absolute() { raw } else { ctx.cwd.join(raw) };
    let mut norm = PathBuf::new();
    for c in joined.components() {
        match c {
            Component::ParentDir => {
                norm.pop();
            }
            Component::CurDir => {}
            c => norm.push(c),
        }
    }
    // Canonicaliza o ancestral existente mais profundo.
    let mut existing = norm.as_path();
    let mut tail = Vec::new();
    while !existing.exists() {
        tail.push(existing.file_name().map(|s| s.to_os_string()));
        existing = existing.parent().ok_or_else(|| anyhow!("caminho inválido"))?;
    }
    let mut real = existing.canonicalize()?;
    for t in tail.into_iter().rev().flatten() {
        real.push(t);
    }
    if !real.starts_with(&ctx.scope) {
        bail!("fora do projeto: {} (escopo: {})", real.display(), ctx.scope.display());
    }
    Ok(real)
}

fn s<'a>(a: &'a Value, k: &str) -> Result<&'a str> {
    a.get(k).and_then(Value::as_str).ok_or_else(|| anyhow!("faltou o argumento '{k}'"))
}

pub fn rel(ctx: &ToolCtx, p: &Path) -> String {
    p.strip_prefix(&ctx.cwd).map(|r| r.display().to_string()).unwrap_or_else(|_| p.display().to_string())
}

pub async fn exec(ctx: &ToolCtx, name: &str, args: &Value) -> Result<String> {
    if ctx.readonly && matches!(name, "write" | "edit") {
        bail!("este agente é somente-leitura");
    }
    match name {
        "read" => read(ctx, args).await,
        "write" => {
            let path = resolve(ctx, s(args, "path")?)?;
            let content = s(args, "content")?;
            if let Some(dir) = path.parent() {
                tokio::fs::create_dir_all(dir).await?;
            }
            tokio::fs::write(&path, content).await?;
            Ok(format!("ok: {} ({} linhas)", rel(ctx, &path), content.lines().count()))
        }
        "edit" => edit(ctx, args).await,
        "glob" => {
            let ctx = ctx.clone();
            let args = args.clone();
            tokio::task::spawn_blocking(move || glob(&ctx, &args)).await?
        }
        "grep" => {
            let ctx = ctx.clone();
            let args = args.clone();
            tokio::task::spawn_blocking(move || grep(&ctx, &args)).await?
        }
        "bash" => {
            let cmd = s(args, "command")?;
            let to = args.get("timeout").and_then(Value::as_u64);
            Ok(ctx.sandbox.run(cmd, &ctx.cwd, ctx.readonly, to, ctx.limit).await)
        }
        "fetch" => fetch(ctx, s(args, "url")?).await,
        _ => bail!("ferramenta desconhecida: {name}"),
    }
}

async fn read(ctx: &ToolCtx, a: &Value) -> Result<String> {
    let path = resolve(ctx, s(a, "path")?)?;
    let meta = tokio::fs::metadata(&path).await.map_err(|e| anyhow!("{}: {e}", rel(ctx, &path)))?;
    if meta.is_dir() {
        let mut rd = tokio::fs::read_dir(&path).await?;
        let mut items = Vec::new();
        while let Some(e) = rd.next_entry().await? {
            let n = e.file_name().to_string_lossy().to_string();
            let dir = e.file_type().await.map(|t| t.is_dir()).unwrap_or(false);
            items.push(if dir { format!("{n}/") } else { n });
        }
        items.sort();
        return Ok(if items.is_empty() { "[diretório vazio]".into() } else { items.join("\n") });
    }
    let bytes = tokio::fs::read(&path).await?;
    if bytes.iter().take(8192).any(|&b| b == 0) {
        return Ok(format!("[arquivo binário, {} bytes]", bytes.len()));
    }
    let text = String::from_utf8_lossy(&bytes);
    let offset = a.get("offset").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
    let limit = a.get("limit").and_then(Value::as_u64).unwrap_or(2000) as usize;
    let total = text.lines().count();
    let mut out = String::with_capacity(bytes.len().min(ctx.limit) + 1024);
    for (i, line) in text.lines().enumerate().skip(offset - 1).take(limit) {
        let line = if line.len() > 2000 { crate::llm::truncate(line, 2000) } else { line.to_string() };
        out.push_str(&format!("{:>5}\t{}\n", i + 1, line));
        if out.len() > ctx.limit {
            out.push_str("[… truncado: use offset/limit]\n");
            break;
        }
    }
    if total == 0 {
        return Ok("[arquivo vazio]".into());
    }
    let shown_end = (offset - 1 + limit).min(total);
    if offset > 1 || shown_end < total {
        out.push_str(&format!("[linhas {offset}-{shown_end} de {total}]"));
    }
    Ok(out)
}

async fn edit(ctx: &ToolCtx, a: &Value) -> Result<String> {
    let path = resolve(ctx, s(a, "path")?)?;
    let old = s(a, "old_string")?;
    let new = s(a, "new_string")?;
    let all = a.get("replace_all").and_then(Value::as_bool).unwrap_or(false);
    let text = tokio::fs::read_to_string(&path).await.map_err(|e| anyhow!("{}: {e}", rel(ctx, &path)))?;
    if old.is_empty() {
        bail!("old_string vazio: use write para criar arquivos");
    }
    let n = text.matches(old).count();
    if n == 0 {
        bail!("old_string não encontrado em {} (leia o arquivo e copie o trecho exato)", rel(ctx, &path));
    }
    if n > 1 && !all {
        bail!("old_string aparece {n} vezes; inclua mais contexto ou use replace_all=true");
    }
    let out = if all { text.replace(old, new) } else { text.replacen(old, new, 1) };
    tokio::fs::write(&path, &out).await?;
    Ok(format!("ok: {} ({} substituição(ões))", rel(ctx, &path), if all { n } else { 1 }))
}

fn walker(ctx: &ToolCtx, a: &Value, glob_key: &str) -> Result<(PathBuf, WalkBuilder)> {
    let root = match a.get("path").and_then(Value::as_str) {
        Some(p) if !p.is_empty() => resolve(ctx, p)?,
        _ => ctx.cwd.clone(),
    };
    let mut wb = WalkBuilder::new(&root);
    wb.hidden(true).git_ignore(true).git_global(false).require_git(false);
    wb.filter_entry(|e| !matches!(e.file_name().to_str(), Some("node_modules" | "target" | ".git" | ".venv" | "__pycache__")));
    if let Some(g) = a.get(glob_key).and_then(Value::as_str).filter(|g| !g.is_empty()) {
        let mut ob = OverrideBuilder::new(&root);
        ob.add(g)?;
        wb.overrides(ob.build()?);
    }
    Ok((root, wb))
}

fn glob(ctx: &ToolCtx, a: &Value) -> Result<String> {
    let (_, wb) = walker(ctx, a, "pattern")?;
    let mut files: Vec<(std::time::SystemTime, String)> = Vec::new();
    for e in wb.build().flatten() {
        if e.file_type().map(|t| t.is_file()).unwrap_or(false) {
            let mt = e.metadata().ok().and_then(|m| m.modified().ok()).unwrap_or(std::time::UNIX_EPOCH);
            files.push((mt, rel(ctx, e.path())));
        }
    }
    // Mais recentes primeiro: costumam ser os relevantes.
    files.sort_by(|a, b| b.0.cmp(&a.0));
    let total = files.len();
    let mut out: Vec<String> = files.into_iter().take(300).map(|f| f.1).collect();
    if out.is_empty() {
        return Ok("[nenhum arquivo]".into());
    }
    if total > 300 {
        out.push(format!("[… {} de {total} arquivos; refine o padrão]", 300));
    }
    Ok(out.join("\n"))
}

fn grep(ctx: &ToolCtx, a: &Value) -> Result<String> {
    let pat = s(a, "pattern")?;
    let re = RegexBuilder::new(pat)
        .case_insensitive(a.get("ignore_case").and_then(Value::as_bool).unwrap_or(false))
        .build()?;
    let (_, mut wb) = walker(ctx, a, "glob")?;
    let hits: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    const MAX: usize = 200;
    wb.threads(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)).build_parallel().run(|| {
        let hits = hits.clone();
        let re = re.clone();
        let ctx = ctx.clone();
        Box::new(move |e| {
            let Ok(e) = e else { return WalkState::Continue };
            if !e.file_type().map(|t| t.is_file()).unwrap_or(false) {
                return WalkState::Continue;
            }
            if e.metadata().map(|m| m.len() > 2 << 20).unwrap_or(true) {
                return WalkState::Continue;
            }
            let Ok(bytes) = std::fs::read(e.path()) else { return WalkState::Continue };
            if bytes.iter().take(1024).any(|&b| b == 0) {
                return WalkState::Continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            let mut local = Vec::new();
            for (i, line) in text.lines().enumerate() {
                if re.is_match(line) {
                    local.push(format!("{}:{}: {}", rel(&ctx, e.path()), i + 1, crate::llm::truncate(line.trim(), 300)));
                }
            }
            if !local.is_empty() {
                let mut h = hits.lock().unwrap();
                h.extend(local);
                if h.len() >= MAX {
                    return WalkState::Quit;
                }
            }
            WalkState::Continue
        })
    });
    let mut h = Arc::try_unwrap(hits).map(|m| m.into_inner().unwrap()).unwrap_or_default();
    if h.is_empty() {
        return Ok("[nenhuma ocorrência]".into());
    }
    h.sort();
    let more = h.len() > MAX;
    h.truncate(MAX);
    let mut out = h.join("\n");
    if more {
        out.push_str("\n[… limite de 200 linhas; refine a busca]");
    }
    Ok(clip(&out, ctx.limit))
}

async fn fetch(ctx: &ToolCtx, url: &str) -> Result<String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        bail!("url precisa começar com http(s)://");
    }
    let r = ctx
        .http
        .get(url)
        .header("user-agent", "forge-agent/0.2")
        .timeout(std::time::Duration::from_secs(25))
        .send()
        .await?;
    let status = r.status();
    let is_html = r
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.contains("html"))
        .unwrap_or(false);
    let body = r.text().await?;
    let text = if is_html { html_to_text(&body) } else { body };
    Ok(clip(&format!("[{status}]\n{text}"), ctx.limit))
}

pub fn html_to_text(html: &str) -> String {
    use std::sync::OnceLock;
    static DROP: OnceLock<regex::Regex> = OnceLock::new();
    static TAG: OnceLock<regex::Regex> = OnceLock::new();
    static WS: OnceLock<regex::Regex> = OnceLock::new();
    let drop = DROP.get_or_init(|| regex::Regex::new(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\s*(script|style|noscript|svg|head)\s*>").unwrap());
    let tag = TAG.get_or_init(|| regex::Regex::new(r"(?s)<[^>]+>").unwrap());
    let ws = WS.get_or_init(|| regex::Regex::new(r"\n\s*\n+").unwrap());
    let t = drop.replace_all(html, "");
    let t = t.replace("</p>", "\n").replace("<br>", "\n").replace("</li>", "\n").replace("</h", "\n</h");
    let t = tag.replace_all(&t, "");
    let t = t.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'");
    ws.replace_all(t.trim(), "\n\n").to_string()
}
