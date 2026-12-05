use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

const DEFAULT: &str = include_str!("../forge.toml");

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub workspace: Workspace,
    pub engine: Engine,
    pub profiles: BTreeMap<String, Profile>,
    pub agent: AgentCfg,
    pub sandbox: SandboxCfg,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Workspace {
    pub root: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Engine {
    pub url: String,
    pub image: String,
    pub container: String,
    pub models_dir: String,
    pub profile: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Profile {
    pub model: String,
    #[serde(default)]
    pub hf_repo: String,
    pub ctx: u32,
    pub parallel: u32,
    #[serde(default)]
    pub args: Vec<String>,
    pub think: Sampling,
    pub fast: Sampling,
}

#[derive(Debug, Clone, Copy, Deserialize, serde::Serialize)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub presence_penalty: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentCfg {
    pub thinking: bool,
    pub max_turns: u32,
    pub compact_at: f32,
    pub tool_output_limit: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SandboxCfg {
    pub network: bool,
    pub gpu: bool,
    pub ro_binds: Vec<String>,
    pub timeout_secs: u64,
}

pub fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/".into()))
}

pub fn expand(p: &str) -> PathBuf {
    if p == "~" {
        home()
    } else if let Some(rest) = p.strip_prefix("~/") {
        home().join(rest)
    } else {
        PathBuf::from(p)
    }
}

pub fn config_dir() -> PathBuf {
    std::env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join(".config"))
        .join("forge")
}

pub fn data_dir() -> PathBuf {
    std::env::var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| home().join(".local/share"))
        .join("forge")
}

fn merge(base: &mut toml::Value, over: toml::Value) {
    match (base, over) {
        (toml::Value::Table(b), toml::Value::Table(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(bv) if bv.is_table() && v.is_table() => merge(bv, v),
                    _ => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

impl Config {
    pub fn load() -> Result<Self> {
        let mut v: toml::Value = toml::from_str(DEFAULT).context("forge.toml embutido")?;
        let path = std::env::var("FORGE_CONFIG")
            .map(PathBuf::from)
            .unwrap_or_else(|_| config_dir().join("forge.toml"));
        if path.exists() {
            let s = std::fs::read_to_string(&path)?;
            let user: toml::Value =
                toml::from_str(&s).with_context(|| format!("erro em {}", path.display()))?;
            merge(&mut v, user);
        }
        Ok(v.try_into()?)
    }

    pub fn profile(&self) -> Result<&Profile> {
        self.profiles
            .get(&self.engine.profile)
            .with_context(|| format!("perfil '{}' não existe em [profiles]", self.engine.profile))
    }
}
