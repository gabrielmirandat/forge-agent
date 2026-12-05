//! Loop do agente e subagentes.
//!
//! Desenho para velocidade com modelo local:
//!  - Cada agente fica preso a um slot do llama-server (`id_slot`). O histórico só
//!    cresce no fim, então cada turno processa apenas os tokens novos.
//!  - Subagentes rodam em slots próprios e em paralelo: o servidor faz batching
//!    contínuo, e a vazão agregada sobe bem acima de um stream só.
//!  - Ferramentas somente-leitura de um mesmo turno rodam em paralelo.
//!  - Skills e agentes aparecem no prompt só como nome + uma linha; o corpo
//!    é carregado quando o modelo pede (contexto pequeno = prefill rápido).

use anyhow::{Context, Result};
use futures_util::future::{join_all, BoxFuture};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::config::{config_dir, Config, Profile};
use crate::llm::{ChatOpts, Delta, Llm, Msg, Timings};
use crate::tools::{self, ToolCtx, READ_ONLY_TOOLS};
use crate::ui;

const BUILTIN_AGENTS: &[&str] = &[
    include_str!("../agents/explorer.md"),
    include_str!("../agents/coder.md"),
    include_str!("../agents/reviewer.md"),
];

#[derive(Clone, Debug)]
pub struct AgentDef {
    pub name: String,
    pub description: String,
    pub tools: Vec<String>,
    pub readonly: bool,
    pub thinking: Option<bool>,
    pub max_turns: u32,
    pub prompt: String,
}

#[derive(Clone, Debug)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub body: String,
}

/// Frontmatter simples `chave: valor` entre linhas `---`.
fn frontmatter(src: &str) -> (Vec<(String, String)>, String) {
    let src = src.trim_start();
    let Some(rest) = src.strip_prefix("---") else { return (vec![], src.to_string()) };
    let Some(end) = rest.find("\n---") else { return (vec![], src.to_string()) };
    let kv = rest[..end]
        .lines()
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().trim_matches('"').to_string()))
        .collect();
    let body = rest[end + 4..].trim_start_matches('-').trim().to_string();
    (kv, body)
}

fn get<'a>(kv: &'a [(String, String)], k: &str) -> Option<&'a str> {
    kv.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str())
}

pub fn parse_agent(src: &str) -> Option<AgentDef> {
    let (kv, body) = frontmatter(src);
    let name = get(&kv, "name")?.to_string();
    let tools = get(&kv, "tools")
        .unwrap_or("read, glob, grep, bash")
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "task") // subagente não cria subagente
        .collect();
    Some(AgentDef {
        name,
        description: get(&kv, "description").unwrap_or("").to_string(),
        tools,
        readonly: get(&kv, "readonly").map(|v| v == "true").unwrap_or(false),
        thinking: get(&kv, "thinking").map(|v| v == "true"),
        max_turns: get(&kv, "max_turns").and_then(|v| v.parse().ok()).unwrap_or(40),
        prompt: body,
    })
}

fn md_files(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut v: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map(|e| e == "md").unwrap_or(false))
        .filter_map(|p| std::fs::read_to_string(&p).ok().map(|s| (p, s)))
        .collect();
    v.sort();
    v
}

/// Embutidos < ~/.config/forge/agents < <projeto>/.forge/agents (mesmo nome sobrescreve).
pub fn load_agents(scope: &Path) -> Vec<AgentDef> {
    let mut defs: Vec<AgentDef> = BUILTIN_AGENTS.iter().filter_map(|s| parse_agent(s)).collect();
    for dir in [config_dir().join("agents"), scope.join(".forge/agents")] {
        for (_, src) in md_files(&dir) {
            if let Some(d) = parse_agent(&src) {
                defs.retain(|x| x.name != d.name);
                defs.push(d);
            }
        }
    }
    defs
}

/// Skills: ~/.config/forge/skills/*.md e <projeto>/.forge/skills/*.md
pub fn load_skills(scope: &Path) -> Vec<Skill> {
    let mut out: Vec<Skill> = Vec::new();
    for dir in [config_dir().join("skills"), scope.join(".forge/skills")] {
        for (p, src) in md_files(&dir) {
            let (kv, body) = frontmatter(&src);
            let name = get(&kv, "name")
                .map(String::from)
                .unwrap_or_else(|| p.file_stem().unwrap().to_string_lossy().to_string());
            out.retain(|s| s.name != name);
            out.push(Skill { name, description: get(&kv, "description").unwrap_or("").to_string(), body });
        }
    }
    out
}

fn today() -> String {
    // Data civil a partir do epoch (algoritmo de Howard Hinnant), sem dependências.
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let z = secs / 86400 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Pool de slots do servidor para subagentes (slot 0 = agente principal).
struct SlotPool {
    sem: Arc<Semaphore>,
    free: Mutex<Vec<u32>>,
}

pub struct SlotGuard<'a> {
    pool: &'a SlotPool,
    pub slot: u32,
    _permit: OwnedSemaphorePermit,
}
impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        self.pool.free.lock().unwrap().push(self.slot);
    }
}

pub struct Shared {
    pub llm: Llm,
    pub cfg: Config,
    pub profile: Profile,
    pub agents: Vec<AgentDef>,
    pub skills: Vec<Skill>,
    pub base: ToolCtx,
    pub ctx_per_slot: u64,
    pub total_slots: u32,
    slots: SlotPool,
    pub turn_stats: Mutex<Timings>,
    sub_counter: std::sync::atomic::AtomicU32,
}

impl Shared {
    pub async fn new(cfg: Config, base: ToolCtx) -> Result<Arc<Self>> {
        let profile = cfg.profile()?.clone();
        let llm = Llm::new(&cfg.engine.url);
        // Pergunta ao servidor quantos slots e quanto contexto ele realmente tem.
        let (mut total_slots, mut ctx) = (profile.parallel, (profile.ctx / profile.parallel.max(1)) as u64);
        if let Ok(p) = llm.get_json("/props").await {
            if let Some(n) = p["total_slots"].as_u64() {
                total_slots = n as u32;
            }
            if let Some(n) = p.pointer("/default_generation_settings/n_ctx").and_then(Value::as_u64) {
                ctx = n;
            }
        }
        let sub: Vec<u32> = (1..total_slots).rev().collect();
        let agents = load_agents(&base.scope);
        let skills = load_skills(&base.scope);
        Ok(Arc::new(Shared {
            llm,
            profile,
            agents,
            skills,
            ctx_per_slot: ctx,
            total_slots,
            slots: SlotPool { sem: Arc::new(Semaphore::new(sub.len().max(1))), free: Mutex::new(sub) },
            turn_stats: Mutex::new(Timings::default()),
            sub_counter: Default::default(),
            base,
            cfg,
        }))
    }

    async fn acquire_slot(&self) -> Option<SlotGuard<'_>> {
        if self.total_slots <= 1 {
            return None; // um slot só: sem pin, o servidor enfileira
        }
        let permit = self.slots.sem.clone().acquire_owned().await.ok()?;
        let slot = self.slots.free.lock().unwrap().pop()?;
        Some(SlotGuard { pool: &self.slots, slot, _permit: permit })
    }
}

pub struct Agent {
    pub shared: Arc<Shared>,
    pub label: Option<String>,
    pub messages: Vec<Msg>,
    tools: Vec<Value>,
    tool_names: Vec<String>,
    pub ctx: ToolCtx,
    pub slot: Option<u32>,
    pub thinking: bool,
    max_turns: u32,
    pub last_ctx: u64,
}

impl Agent {
    pub fn main(shared: Arc<Shared>) -> Self {
        let mut names: Vec<String> =
            ["read", "write", "edit", "glob", "grep", "bash", "fetch"].iter().map(|s| s.to_string()).collect();
        if !shared.agents.is_empty() {
            names.push("task".into());
        }
        if !shared.skills.is_empty() {
            names.push("skill".into());
        }
        let system = main_prompt(&shared);
        let ctx = shared.base.clone();
        let thinking = shared.cfg.agent.thinking;
        let max_turns = shared.cfg.agent.max_turns;
        let slot = if shared.total_slots > 1 { Some(0) } else { None };
        let mut a = Agent {
            tools: vec![],
            tool_names: vec![],
            messages: vec![Msg::system(system)],
            label: None,
            ctx,
            slot,
            thinking,
            max_turns,
            last_ctx: 0,
            shared,
        };
        a.set_tools(names);
        a
    }

    fn sub(shared: Arc<Shared>, def: &AgentDef, slot: Option<u32>) -> Self {
        let n = shared.sub_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let mut ctx = shared.base.clone();
        ctx.readonly = def.readonly;
        let env = env_block(&shared, def.readonly);
        let system = format!("{}\n\n{env}", def.prompt);
        let mut a = Agent {
            tools: vec![],
            tool_names: vec![],
            messages: vec![Msg::system(system)],
            label: Some(format!("{}#{n}", def.name)),
            ctx,
            slot,
            thinking: def.thinking.unwrap_or(false),
            max_turns: def.max_turns,
            last_ctx: 0,
            shared,
        };
        let mut names = def.tools.clone();
        if def.readonly {
            names.retain(|t| t != "write" && t != "edit");
        }
        a.set_tools(names);
        a
    }

    fn set_tools(&mut self, names: Vec<String>) {
        self.tools = names
            .iter()
            .filter_map(|n| match n.as_str() {
                "task" => Some(task_spec(&self.shared.agents)),
                "skill" => Some(skill_spec(&self.shared.skills)),
                other => tools::spec(other),
            })
            .collect();
        self.tool_names = names;
    }

    pub fn reset(&mut self) {
        self.messages.truncate(1);
        self.last_ctx = 0;
    }

    /// Depois de um Ctrl-C: garante que toda tool call tem resposta,
    /// senão o próximo request fica com histórico inválido.
    pub fn repair(&mut self) {
        let Some(pos) = self.messages.iter().rposition(|m| m.role == "assistant" && !m.tool_calls.is_empty()) else {
            return;
        };
        let answered: Vec<String> =
            self.messages[pos + 1..].iter().filter_map(|m| m.tool_call_id.clone()).collect();
        let missing: Vec<String> = self.messages[pos]
            .tool_calls
            .iter()
            .filter(|c| !answered.contains(&c.id))
            .map(|c| c.id.clone())
            .collect();
        for id in missing {
            self.messages.push(Msg::tool(&id, "[interrompido pelo usuário]"));
        }
    }

    pub fn run(&mut self, input: String) -> BoxFuture<'_, Result<String>> {
        Box::pin(async move {
            self.messages.push(Msg::user(input));
            for _ in 0..self.max_turns {
                let limit = (self.shared.ctx_per_slot as f32 * self.shared.cfg.agent.compact_at) as u64;
                if self.last_ctx > limit {
                    self.compact().await?;
                }
                let sampling = if self.thinking { self.shared.profile.think } else { self.shared.profile.fast };
                let opts = ChatOpts { tools: &self.tools, sampling, thinking: self.thinking, slot: self.slot, max_tokens: None };
                let is_main = self.label.is_none();
                let mut on_delta = |d: Delta| {
                    if is_main {
                        match d {
                            Delta::Reasoning(s) => ui::thinking(s),
                            Delta::Content(s) => ui::text(s),
                        }
                    }
                };
                let reply = self.shared.llm.chat(&self.messages, &opts, &mut on_delta).await?;
                if is_main {
                    ui::end_text();
                }
                self.shared.turn_stats.lock().unwrap().add(&reply.timings);
                self.last_ctx = reply.timings.ctx_used();
                let calls = reply.msg.tool_calls.clone();
                let content = reply.msg.content.clone().unwrap_or_default();
                self.messages.push(reply.msg);
                if calls.is_empty() {
                    return Ok(content);
                }
                let results = self.exec_calls(&calls).await;
                for (c, r) in calls.iter().zip(results) {
                    self.messages.push(Msg::tool(&c.id, r));
                }
            }
            Ok(format!("[parei após {} turnos sem concluir]", self.max_turns))
        })
    }

    /// Chamadas consecutivas somente-leitura (e `task`) rodam juntas;
    /// as que escrevem (write/edit/bash) são barreiras e rodam na ordem.
    async fn exec_calls(&self, calls: &[crate::llm::ToolCall]) -> Vec<String> {
        let mut out = Vec::with_capacity(calls.len());
        let mut i = 0;
        while i < calls.len() {
            let mut j = i;
            while j < calls.len() && READ_ONLY_TOOLS.contains(&calls[j].function.name.as_str()) {
                j += 1;
            }
            if j > i {
                out.extend(join_all(calls[i..j].iter().map(|c| self.exec_one(c))).await);
                i = j;
            } else {
                out.push(self.exec_one(&calls[i]).await);
                i += 1;
            }
        }
        out
    }

    async fn exec_one(&self, c: &crate::llm::ToolCall) -> String {
        let name = c.function.name.as_str();
        let label = self.label.as_deref();
        let args: Value = match serde_json::from_str(&c.function.arguments) {
            Ok(v) => v,
            Err(e) => {
                ui::tool_start(label, name, &c.function.arguments);
                let msg = format!("erro: argumentos não são JSON válido ({e}). Envie de novo.");
                ui::tool_end(label, false, &msg);
                return msg;
            }
        };
        if !self.tool_names.iter().any(|t| t == name) {
            return format!("erro: ferramenta '{name}' não existe. Disponíveis: {}", self.tool_names.join(", "));
        }
        ui::tool_start(label, name, &summarize(name, &args));
        let res = match name {
            "task" => self.task(&args).await,
            "skill" => self.skill(&args),
            _ => tools::exec(&self.ctx, name, &args).await,
        };
        match res {
            Ok(s) => {
                if name != "task" {
                    ui::tool_end(label, true, &s);
                }
                s
            }
            Err(e) => {
                let msg = format!("erro: {e:#}");
                ui::tool_end(label, false, &msg);
                msg
            }
        }
    }

    async fn task(&self, a: &Value) -> Result<String> {
        let name = a["agent"].as_str().context("faltou 'agent'")?;
        let prompt = a["prompt"].as_str().context("faltou 'prompt'")?;
        let def = self
            .shared
            .agents
            .iter()
            .find(|d| d.name == name)
            .with_context(|| format!("agente '{name}' não existe"))?
            .clone();
        let guard = self.shared.acquire_slot().await;
        let mut sub = Agent::sub(self.shared.clone(), &def, guard.as_ref().map(|g| g.slot));
        let label = sub.label.clone().unwrap();
        let t0 = std::time::Instant::now();
        let out = sub.run(prompt.to_string()).await;
        drop(guard);
        let secs = t0.elapsed().as_secs_f64();
        match out {
            Ok(s) => {
                ui::tool_end(Some(&label), true, &format!("concluído em {secs:.1}s"));
                Ok(crate::sandbox::clip(&s, self.ctx.limit))
            }
            Err(e) => Err(e),
        }
    }

    fn skill(&self, a: &Value) -> Result<String> {
        let name = a["name"].as_str().context("faltou 'name'")?;
        self.shared
            .skills
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.body.clone())
            .with_context(|| format!("skill '{name}' não existe"))
    }

    /// Resume a conversa quando o contexto enche. Custa um prefill, mas só acontece raramente.
    pub async fn compact(&mut self) -> Result<()> {
        if self.messages.len() < 4 {
            return Ok(());
        }
        let last_user = self
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .and_then(|m| m.content.clone())
            .unwrap_or_default();
        let mut req = self.messages.clone();
        self.repair_into(&mut req);
        req.push(Msg::user(
            "Summarize this conversation so work can continue from the summary alone: the goal, \
             decisions made, files created/changed (paths), commands that matter, current state, \
             open problems and next steps. Dense bullet points, no preamble.",
        ));
        let opts = ChatOpts { tools: &[], sampling: self.shared.profile.fast, thinking: false, slot: self.slot, max_tokens: Some(4096) };
        if self.label.is_none() {
            ui::info("  ⟳ compactando contexto…");
        }
        let r = self.shared.llm.chat(&req, &opts, &mut |_| {}).await?;
        let summary = r.msg.content.unwrap_or_default();
        self.messages.truncate(1);
        self.messages.push(Msg::user(format!(
            "[Resumo do trabalho anterior]\n{summary}\n\n[Última instrução do usuário]\n{last_user}\n\nContinue de onde parou."
        )));
        self.last_ctx = 0;
        Ok(())
    }

    fn repair_into(&self, msgs: &mut Vec<Msg>) {
        if let Some(last) = msgs.last() {
            if last.role == "assistant" && !last.tool_calls.is_empty() {
                let ids: Vec<String> = last.tool_calls.iter().map(|c| c.id.clone()).collect();
                for id in ids {
                    msgs.push(Msg::tool(&id, "[pendente]"));
                }
            }
        }
    }
}

fn summarize(name: &str, a: &Value) -> String {
    let g = |k: &str| a.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    match name {
        "bash" => g("command").lines().next().unwrap_or("").to_string(),
        "read" | "write" | "edit" => g("path"),
        "glob" => g("pattern"),
        "grep" => format!("{}  {}", g("pattern"), g("path")),
        "fetch" => g("url"),
        "task" => format!("{}: {}", g("agent"), g("prompt").replace('\n', " ")),
        "skill" => g("name"),
        _ => a.to_string(),
    }
}

fn task_spec(agents: &[AgentDef]) -> Value {
    let list: Vec<String> = agents.iter().map(|a| format!("- {}: {}", a.name, a.description)).collect();
    tools::func(
        "task",
        &format!(
            "Delegate a self-contained task to a subagent with its own fresh context. Several task calls in the same reply run IN PARALLEL. The subagent does not see this conversation: give complete instructions (paths, goal, constraints, expected output). Returns its final report.\nAgents:\n{}",
            list.join("\n")
        ),
        json!({"agent": {"type": "string", "enum": agents.iter().map(|a| a.name.clone()).collect::<Vec<_>>()},
               "prompt": {"type": "string"}}),
        &["agent", "prompt"],
    )
}

fn skill_spec(skills: &[Skill]) -> Value {
    let list: Vec<String> = skills.iter().map(|s| format!("- {}: {}", s.name, s.description)).collect();
    tools::func(
        "skill",
        &format!("Load the full instructions of a skill when the task matches it.\nSkills:\n{}", list.join("\n")),
        json!({"name": {"type": "string", "enum": skills.iter().map(|s| s.name.clone()).collect::<Vec<_>>()}}),
        &["name"],
    )
}

fn env_block(s: &Shared, readonly: bool) -> String {
    let b = &s.base;
    let net = if s.cfg.sandbox.network { "on" } else { "off" };
    let ro = if readonly {
        "\n- You are READ-ONLY: bash runs on a throwaway overlay (builds/tests work, every change is discarded)."
    } else {
        ""
    };
    format!(
        "# Environment\n- Date: {}\n- Working directory: {}\n- Writable scope: {} (nothing outside it exists for you)\n- bash runs in a sandbox: fake $HOME, no SSH keys or credentials (git push/ssh will fail: leave that to the user), network {net}. Each bash call is a fresh shell starting in the working directory.{ro}",
        today(),
        b.cwd.display(),
        b.scope.display()
    )
}

fn main_prompt(s: &Shared) -> String {
    let mut p = String::from(
        "You are forge, a coding agent running fully locally on the user's machine. You build and change software projects using your tools.\n\n\
# How to work\n\
- Act, don't narrate: use tools to inspect, change and verify. Never guess file contents.\n\
- Explore first (glob/grep/read), read a file before editing it, prefer `edit` over rewriting whole files.\n\
- Keep changes minimal and in the existing style. After changing code, build or run tests to verify.\n\
- Use `task` to delegate independent work: e.g. several `explorer` calls in one reply to map different areas in parallel, or `coder` subagents for separate modules. Do small things yourself.\n\
- To start a new project from the repos root, create its directory and work inside it (`git init` in bash).\n\
- Reply in the user's language (usually Brazilian Portuguese). Be concise: final answer = what changed, where, and how to run/verify it.\n\n",
    );
    p.push_str(&env_block(s, false));
    // Memória do projeto, no fim do prompt (estável durante a sessão).
    for f in ["FORGE.md", "AGENTS.md", "CLAUDE.md"] {
        let path = s.base.scope.join(f);
        if let Ok(t) = std::fs::read_to_string(&path) {
            p.push_str(&format!("\n\n# Project notes ({f})\n{}", crate::sandbox::clip(&t, 12000)));
            break;
        }
    }
    p
}
