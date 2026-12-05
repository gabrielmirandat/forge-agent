//! Saída de terminal: texto em streaming, pensamento em cinza, uma linha por ferramenta.

use std::io::Write;
use std::sync::Mutex;

use crate::llm::Timings;

pub const DIM: &str = "\x1b[2m";
pub const BOLD: &str = "\x1b[1m";
pub const CYAN: &str = "\x1b[36m";
pub const GREEN: &str = "\x1b[32m";
pub const RED: &str = "\x1b[31m";
pub const YELLOW: &str = "\x1b[33m";
pub const MAGENTA: &str = "\x1b[35m";
pub const RESET: &str = "\x1b[0m";

#[derive(PartialEq, Clone, Copy)]
enum Mode {
    LineStart,
    Text,
    Thinking,
}

static STATE: Mutex<Mode> = Mutex::new(Mode::LineStart);
pub static SHOW_THINKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn out(s: &str) {
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(s.as_bytes());
    let _ = o.flush();
}

fn ensure_line_start(m: &mut Mode) {
    if *m != Mode::LineStart {
        out(&format!("{RESET}\n"));
        *m = Mode::LineStart;
    }
}

pub fn thinking(s: &str) {
    if !SHOW_THINKING.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut m = STATE.lock().unwrap();
    if *m != Mode::Thinking {
        ensure_line_start(&mut m);
        out(DIM);
        *m = Mode::Thinking;
    }
    out(s);
}

pub fn text(s: &str) {
    let mut m = STATE.lock().unwrap();
    if *m == Mode::Thinking {
        out(&format!("{RESET}\n"));
        *m = Mode::LineStart;
    }
    if *m == Mode::LineStart && s.trim().is_empty() {
        return; // não começa resposta com linhas em branco
    }
    out(s);
    *m = if s.ends_with('\n') { Mode::LineStart } else { Mode::Text };
}

pub fn end_text() {
    let mut m = STATE.lock().unwrap();
    ensure_line_start(&mut m);
}

pub fn line(s: &str) {
    let mut m = STATE.lock().unwrap();
    ensure_line_start(&mut m);
    out(&format!("{s}{RESET}\n"));
}

pub fn tool_start(label: Option<&str>, name: &str, summary: &str) {
    let who = match label {
        Some(l) => format!("{MAGENTA}  ↳ {l}{RESET} "),
        None => String::new(),
    };
    line(&format!("{who}{CYAN}● {BOLD}{name}{RESET} {DIM}{}", crate::llm::truncate(summary, 110)));
}

pub fn tool_end(label: Option<&str>, ok: bool, result: &str) {
    let first = result.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
    let n = result.lines().count();
    let more = if n > 1 { format!(" (+{} linhas)", n - 1) } else { String::new() };
    let indent = if label.is_some() { "      " } else { "  " };
    let color = if ok { DIM } else { RED };
    line(&format!("{indent}{color}⎿ {}{more}", crate::llm::truncate(first, 120)));
}

pub fn k(n: u64) -> String {
    if n >= 1000 { format!("{:.1}k", n as f64 / 1000.0) } else { n.to_string() }
}

pub fn stats(t: &Timings, wall_ms: f64, ctx_used: u64, ctx_max: u64) {
    line(&format!(
        "{DIM}  {GREEN}{:.0} tok/s{RESET}{DIM} · {} gerados · prompt {} novos + {} em cache ({:.0} tok/s) · ctx {}/{} · {:.1}s",
        t.gen_tps(),
        k(t.predicted_n),
        k(t.prompt_n),
        k(t.cache_n),
        t.prompt_tps(),
        k(ctx_used),
        k(ctx_max),
        wall_ms / 1000.0
    ));
}

pub fn error(s: &str) {
    line(&format!("{RED}✗ {s}"));
}

pub fn info(s: &str) {
    line(&format!("{DIM}{s}"));
}
