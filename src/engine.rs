//! Gestão da engine (llama-server CUDA em container) e benchmark.

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;

use crate::config::{expand, Config};
use crate::ui::{self, BOLD, DIM, GREEN, RESET};

const DOCKERFILE: &str = include_str!("../engine/Dockerfile");

fn port(cfg: &Config) -> String {
    cfg.engine.url.rsplit(':').next().unwrap_or("8080").trim_end_matches('/').to_string()
}

async fn docker(args: &[&str]) -> Result<String> {
    let o = Command::new("docker").args(args).output().await.context("docker não encontrado")?;
    if !o.status.success() {
        bail!("docker {}: {}", args.first().unwrap_or(&""), String::from_utf8_lossy(&o.stderr).trim());
    }
    Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
}

pub async fn build(cfg: &Config) -> Result<()> {
    ui::info("compilando llama.cpp com CUDA (sm_120) em container…");
    let mut child = Command::new("docker")
        .args(["build", "-t", &cfg.engine.image, "-"])
        .stdin(Stdio::piped())
        .spawn()?;
    {
        use tokio::io::AsyncWriteExt;
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(DOCKERFILE.as_bytes()).await?;
    }
    if !child.wait().await?.success() {
        bail!("build falhou");
    }
    ui::line(&format!("{GREEN}✓ imagem {} pronta", cfg.engine.image));
    Ok(())
}

pub async fn up(cfg: &Config) -> Result<()> {
    let p = cfg.profile()?;
    let models = expand(&cfg.engine.models_dir);
    let model_path = models.join(&p.model);
    if !model_path.exists() {
        bail!("modelo não encontrado: {}\nbaixe com: forge pull {}", model_path.display(), cfg.engine.profile);
    }
    let name = &cfg.engine.container;
    let _ = docker(&["rm", "-f", name]).await;
    let models_s = format!("{}:/models:ro", models.display());
    let port_map = format!("127.0.0.1:{}:8080", port(cfg));
    let m = format!("/models/{}", p.model);
    let ctx = p.ctx.to_string();
    let par = p.parallel.to_string();
    let mut args: Vec<&str> = vec![
        "run", "-d", "--name", name, "--gpus", "all", "--ipc", "host",
        "-p", &port_map, "-v", &models_s, &cfg.engine.image,
        "-m", &m, "-c", &ctx, "-np", &par, "--alias", &cfg.engine.profile,
    ];
    args.extend(p.args.iter().map(String::as_str));
    docker(&args).await?;
    ui::info(&format!("subindo {} ({} ctx, {} slots)…", p.model, ui::k(p.ctx as u64), p.parallel));

    let llm = crate::llm::Llm::new(&cfg.engine.url);
    let t0 = Instant::now();
    loop {
        if llm.health().await {
            break;
        }
        let running = docker(&["inspect", "-f", "{{.State.Running}}", name]).await.unwrap_or_default();
        if running != "true" {
            let logs = docker(&["logs", "--tail", "40", name]).await.unwrap_or_default();
            let o = Command::new("docker").args(["logs", "--tail", "40", name]).output().await?;
            bail!("engine caiu ao iniciar:\n{logs}{}", String::from_utf8_lossy(&o.stderr));
        }
        if t0.elapsed() > Duration::from_secs(900) {
            bail!("timeout esperando a engine (veja: forge engine logs)");
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    ui::line(&format!("{GREEN}✓ engine pronta em {:.0}s{RESET} {DIM}→ {}", t0.elapsed().as_secs_f64(), cfg.engine.url));
    status(cfg).await
}

pub async fn down(cfg: &Config) -> Result<()> {
    docker(&["rm", "-f", &cfg.engine.container]).await?;
    ui::info("engine parada (VRAM liberada)");
    Ok(())
}

pub async fn logs(cfg: &Config) -> Result<()> {
    Command::new("docker").args(["logs", "--tail", "200", &cfg.engine.container]).status().await?;
    Ok(())
}

pub async fn status(cfg: &Config) -> Result<()> {
    let llm = crate::llm::Llm::new(&cfg.engine.url);
    if !llm.health().await {
        println!("engine: {}parada{RESET} ({})", ui::RED, cfg.engine.url);
    } else {
        let p = llm.get_json("/props").await.unwrap_or_default();
        let model = p["model_path"].as_str().unwrap_or("?").rsplit('/').next().unwrap_or("?");
        println!(
            "engine: {GREEN}ok{RESET} · {BOLD}{model}{RESET} · {} slots · {} ctx/slot",
            p["total_slots"],
            p.pointer("/default_generation_settings/n_ctx").unwrap_or(&json!("?"))
        );
        if let Ok(slots) = llm.get_json("/slots").await {
            let busy = slots.as_array().map(|a| a.iter().filter(|s| s["is_processing"].as_bool() == Some(true)).count()).unwrap_or(0);
            println!("slots ocupados: {busy}");
        }
    }
    if let Ok(o) = Command::new("nvidia-smi")
        .args(["--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"])
        .output()
        .await
    {
        for l in String::from_utf8_lossy(&o.stdout).lines() {
            println!("{DIM}gpu {l}{RESET}");
        }
    }
    Ok(())
}

pub async fn pull(cfg: &Config) -> Result<()> {
    let p = cfg.profile()?;
    if p.hf_repo.is_empty() {
        bail!("perfil sem hf_repo");
    }
    let dir = expand(&cfg.engine.models_dir);
    std::fs::create_dir_all(&dir)?;
    let url = format!("https://huggingface.co/{}/resolve/main/{}", p.hf_repo, p.model);
    ui::info(&format!("baixando {url}"));
    let ok = Command::new("curl")
        .args(["-L", "--fail", "-C", "-", "-#", "-o"])
        .arg(dir.join(&p.model))
        .arg(&url)
        .status()
        .await?
        .success();
    if !ok {
        bail!("download falhou (rode de novo para continuar de onde parou)");
    }
    ui::line(&format!("{GREEN}✓ {}", p.model));
    Ok(())
}

const BENCH_PROMPT: &str = "Write a complete, well-commented Rust implementation of a generic binary min-heap with push, pop, peek, from_vec (heapify) and an iterator, plus unit tests.";

async fn one(http: &reqwest::Client, url: &str, body: Value) -> Result<Value> {
    let r = http.post(format!("{url}/v1/chat/completions")).json(&body).send().await?;
    if !r.status().is_success() {
        bail!("{}", r.text().await.unwrap_or_default());
    }
    Ok(r.json::<Value>().await?)
}

pub async fn bench(cfg: &Config, n: Option<u32>) -> Result<()> {
    let llm = crate::llm::Llm::new(&cfg.engine.url);
    if !llm.health().await {
        bail!("engine parada (forge engine up)");
    }
    let props = llm.get_json("/props").await?;
    let slots = props["total_slots"].as_u64().unwrap_or(1) as u32;
    let max_n = n.unwrap_or(slots).min(slots).max(1);
    let http = reqwest::Client::new();
    let url = cfg.engine.url.trim_end_matches('/');
    println!("{BOLD}geração{RESET} {DIM}(512 tokens por stream, sem thinking){RESET}");

    let mut levels = vec![1u32];
    let mut c = 2;
    while c <= max_n {
        levels.push(c);
        c *= 2;
    }
    if *levels.last().unwrap() != max_n {
        levels.push(max_n);
    }
    for conc in levels {
        let t0 = Instant::now();
        let futs = (0..conc).map(|i| {
            let body = json!({
                "messages": [{"role": "user", "content": format!("{BENCH_PROMPT} (variant {i})")}],
                "max_tokens": 512, "ignore_eos": true, "temperature": 0.7, "top_k": 20,
                "cache_prompt": false, "id_slot": if slots > 1 { i as i64 } else { -1 },
                "chat_template_kwargs": {"enable_thinking": false},
            });
            one(&http, url, body)
        });
        let res = futures_util::future::join_all(futs).await;
        let wall = t0.elapsed().as_secs_f64();
        let mut tokens = 0u64;
        let mut per: Vec<f64> = Vec::new();
        for r in res {
            let r = r?;
            let t = &r["timings"];
            tokens += t["predicted_n"].as_u64().unwrap_or(0);
            per.push(t["predicted_per_second"].as_f64().unwrap_or(0.0));
        }
        let avg = per.iter().sum::<f64>() / per.len() as f64;
        println!(
            "  {conc} stream(s): {GREEN}{:>6.1} tok/s agregado{RESET}  {DIM}({avg:.1} tok/s por stream, {tokens} tokens em {wall:.1}s){RESET}",
            tokens as f64 / wall
        );
    }

    println!("{BOLD}prefill{RESET} {DIM}(prompt longo, sem cache){RESET}");
    let para = "The quick brown fox jumps over the lazy dog while the compiler checks every borrow and lifetime in the module. ";
    for reps in [80usize, 700] {
        let body = json!({
            "messages": [{"role": "user", "content": format!("{}\nSummarize in one word.", para.repeat(reps))}],
            "max_tokens": 1, "cache_prompt": false, "id_slot": 0,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let r = one(&http, url, body).await?;
        let t = &r["timings"];
        println!(
            "  {:>6} tokens: {GREEN}{:>7.0} tok/s{RESET}",
            t["prompt_n"].as_u64().unwrap_or(0),
            t["prompt_per_second"].as_f64().unwrap_or(0.0)
        );
    }
    Ok(())
}
