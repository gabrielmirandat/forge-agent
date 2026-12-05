mod agent;
mod config;
mod engine;
mod llm;
mod sandbox;
mod tools;
mod ui;

use anyhow::{bail, Context, Result};
use std::path::PathBuf;
use std::sync::Arc;

use crate::agent::{Agent, Shared};
use crate::config::{data_dir, expand, Config};
use crate::llm::Timings;
use crate::sandbox::Sandbox;
use crate::tools::ToolCtx;
use crate::ui::{BOLD, CYAN, DIM, RESET, YELLOW};

const HELP: &str = "\
forge: agente de código local (llama.cpp/CUDA + Rust)

uso:
  forge                      sessão interativa no diretório atual (dentro de ~/repos)
  forge -p \"tarefa\"          executa uma tarefa e sai
  forge new <nome>           cria ~/repos/<nome> (git init) e abre a sessão nele

  forge engine build         compila a engine (llama.cpp + CUDA) em container
  forge engine up [perfil]   sobe o modelo nas GPUs
  forge engine down|status|logs
  forge pull [perfil]        baixa o GGUF do perfil (Hugging Face)
  forge bench                mede tok/s (1 stream e N paralelos)
  forge config               mostra a configuração efetiva

na sessão: /help /clear /compact /agents /skills /think /stats /exit · Ctrl-C interrompe";

#[tokio::main]
async fn main() {
    if let Err(e) = real_main().await {
        ui::error(&format!("{e:#}"));
        std::process::exit(1);
    }
}

async fn real_main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = Config::load()?;
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["-h" | "--help" | "help"] => {
            println!("{HELP}");
            Ok(())
        }
        ["engine", "build"] => engine::build(&cfg).await,
        ["engine", "up", rest @ ..] => {
            if let Some(p) = rest.first() {
                cfg.engine.profile = p.to_string();
            }
            engine::up(&cfg).await
        }
        ["engine", "down"] => engine::down(&cfg).await,
        ["engine", "status"] => engine::status(&cfg).await,
        ["engine", "logs"] => engine::logs(&cfg).await,
        ["pull", rest @ ..] => {
            if let Some(p) = rest.first() {
                cfg.engine.profile = p.to_string();
            }
            engine::pull(&cfg).await
        }
        ["bench", rest @ ..] => engine::bench(&cfg, rest.first().and_then(|s| s.parse().ok())).await,
        ["config"] => {
            println!("{cfg:#?}");
            Ok(())
        }
        ["new", name] => {
            let root = expand(&cfg.workspace.root);
            if name.contains('/') || name.starts_with('.') {
                bail!("nome inválido: {name}");
            }
            let dir = root.join(name);
            if dir.exists() {
                bail!("{} já existe", dir.display());
            }
            std::fs::create_dir_all(&dir)?;
            std::process::Command::new("git").arg("init").arg("-q").current_dir(&dir).status()?;
            ui::info(&format!("criado {}", dir.display()));
            session(cfg, dir, None).await
        }
        ["-p", prompt @ ..] if !prompt.is_empty() => {
            session(cfg, std::env::current_dir()?, Some(prompt.join(" "))).await
        }
        [] => session(cfg, std::env::current_dir()?, None).await,
        _ => {
            println!("{HELP}");
            bail!("comando desconhecido: {}", args.join(" "))
        }
    }
}

/// Escopo = o projeto (primeiro nível abaixo de ~/repos), ou ~/repos se aberto na raiz.
fn scope_for(cfg: &Config, cwd: &std::path::Path) -> Result<PathBuf> {
    let root = expand(&cfg.workspace.root)
        .canonicalize()
        .with_context(|| format!("workspace {} não existe", cfg.workspace.root))?;
    let cwd = cwd.canonicalize()?;
    if cwd == root {
        return Ok(root);
    }
    let rel = cwd
        .strip_prefix(&root)
        .map_err(|_| anyhow::anyhow!("rode o forge dentro de {} (atual: {})", root.display(), cwd.display()))?;
    Ok(root.join(rel.components().next().unwrap()))
}

async fn session(cfg: Config, cwd: PathBuf, one_shot: Option<String>) -> Result<()> {
    let cwd = cwd.canonicalize()?;
    let scope = scope_for(&cfg, &cwd)?;
    let workspace = expand(&cfg.workspace.root).canonicalize()?;
    let sandbox = Sandbox::new(scope.clone(), workspace, &cfg.sandbox);
    let http = reqwest::Client::builder().build()?;
    let base = ToolCtx { scope: scope.clone(), cwd, sandbox, readonly: false, limit: cfg.agent.tool_output_limit, http };

    let llm = llm::Llm::new(&cfg.engine.url);
    if !llm.health().await {
        bail!("engine não responde em {}. Suba com: forge engine up", cfg.engine.url);
    }
    let shared: Arc<Shared> = Shared::new(cfg, base).await?;
    let mut agent = Agent::main(shared.clone());

    if let Some(p) = one_shot {
        ui::SHOW_THINKING.store(false, std::sync::atomic::Ordering::Relaxed);
        turn(&mut agent, p).await;
        return Ok(());
    }

    println!(
        "{BOLD}forge{RESET} {DIM}· {} · {} · {} slots × {} ctx · escopo {}{RESET}",
        shared.cfg.engine.profile,
        shared.profile.model.trim_end_matches(".gguf"),
        shared.total_slots,
        ui::k(shared.ctx_per_slot),
        scope.display()
    );
    println!("{DIM}/help para comandos · Ctrl-C interrompe · Ctrl-D sai{RESET}");

    let hist = data_dir().join("history");
    let mut rl = rustyline::DefaultEditor::new()?;
    let _ = rl.load_history(&hist);
    let mut session_stats = Timings::default();
    loop {
        let line = tokio::task::block_in_place(|| rl.readline(&format!("{CYAN}› {RESET}")));
        let line = match line {
            Ok(l) => l,
            Err(rustyline::error::ReadlineError::Interrupted) => continue,
            Err(_) => break,
        };
        let input = line.trim().to_string();
        if input.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(&input);
        let _ = rl.save_history(&hist);
        match input.as_str() {
            "/exit" | "/quit" => break,
            "/help" => println!("{HELP}"),
            "/clear" => {
                agent.reset();
                ui::info("conversa limpa");
            }
            "/compact" => match agent.compact().await {
                Ok(_) => ui::info("contexto compactado"),
                Err(e) => ui::error(&format!("{e:#}")),
            },
            "/think" => {
                agent.thinking = !agent.thinking;
                ui::info(&format!("pensamento {}", if agent.thinking { "ligado" } else { "desligado" }));
            }
            "/agents" => {
                for d in &shared.agents {
                    println!("  {BOLD}{}{RESET}{DIM} [{}]{} {}{RESET}", d.name, d.tools.join(","), if d.readonly { " ro" } else { "" }, d.description);
                }
            }
            "/skills" => {
                if shared.skills.is_empty() {
                    ui::info("nenhum skill (~/.config/forge/skills/*.md ou .forge/skills/*.md)");
                }
                for s in &shared.skills {
                    println!("  {BOLD}{}{RESET}{DIM} {}{RESET}", s.name, s.description);
                }
            }
            "/stats" => {
                println!(
                    "{DIM}sessão: {} tokens gerados · {} de prompt processados · {} reaproveitados do cache · média {:.0} tok/s{RESET}",
                    ui::k(session_stats.predicted_n),
                    ui::k(session_stats.prompt_n),
                    ui::k(session_stats.cache_n),
                    session_stats.gen_tps()
                );
            }
            s if s.starts_with('/') => ui::error("comando desconhecido (/help)"),
            _ => {
                let t = turn(&mut agent, input).await;
                session_stats.add(&t);
            }
        }
    }
    Ok(())
}

async fn turn(agent: &mut Agent, input: String) -> Timings {
    *agent.shared.turn_stats.lock().unwrap() = Timings::default();
    let t0 = std::time::Instant::now();
    tokio::select! {
        r = agent.run(input) => {
            if let Err(e) = r { ui::error(&format!("{e:#}")); }
        }
        _ = tokio::signal::ctrl_c() => {
            ui::line(&format!("{YELLOW}⏹ interrompido"));
        }
    }
    agent.repair();
    let t = *agent.shared.turn_stats.lock().unwrap();
    ui::stats(&t, t0.elapsed().as_secs_f64() * 1000.0, agent.last_ctx, agent.shared.ctx_per_slot);
    t
}
