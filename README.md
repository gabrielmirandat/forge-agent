# forge

Agente de código 100% local, no estilo do Claude Code. O agente é escrito em Rust, sem frameworks, e o modelo roda no llama.cpp compilado com CUDA para a sua GPU. Os subagentes rodam em paralelo e cada comando executa num sandbox que só enxerga o projeto atual.

```
forge (Rust, 6.7 MB)  ── HTTP/SSE localhost ──▶  llama-server (C++/CUDA, container)
  ├─ agente principal  → slot 0                   Qwen3.6-35B-A3B Q4_K_XL
  ├─ subagentes        → slots 1..3 (paralelos)   tensor parallel nas 2 GPUs
  └─ ferramentas ── bash ──▶ bubblewrap (só o projeto visível)
```

## Começo rápido

```bash
cargo install --path .        # instala `forge` em ~/.cargo/bin
forge engine build            # compila llama.cpp + CUDA (sm_120) em container, ~5 min
forge pull                    # baixa o modelo do perfil padrão (22 GB)
forge engine up               # sobe nas GPUs (~15 s com o modelo em cache)

cd ~/repos/meu-projeto && forge          # sessão interativa
forge -p "rode os testes e corrija o que falhar"   # tarefa única
forge new minha-ideia                    # cria ~/repos/minha-ideia e abre a sessão
```

Na sessão: `/clear` `/compact` `/agents` `/skills` `/think` `/stats` `/exit`. **Ctrl-C** interrompe o turno.

## Performance medida (2× RTX 5060 Ti 16 GB, `forge bench`)

| config | 1 stream | 4 streams (agregado) | reescrevendo código |
|---|---|---|---|
| `-sm layer` | 103 tok/s | 255 tok/s | – |
| `-sm tensor` | 135 tok/s | 332 tok/s | ~120 tok/s |
| `-sm tensor` + ngram-mod (padrão) | 115 tok/s | 261 tok/s | **~800 tok/s** |

Prefill: 4.5k a 7k tok/s. As otimizações que fazem diferença:

- **Cache de prefixo por slot.** Cada agente fica preso a um slot (`id_slot`) e o histórico só cresce no fim. O raciocínio volta no histórico (`reasoning_content`), então o template renderiza o mesmo prefixo e cada turno processa só os tokens novos. Num teste típico, 8.5k tokens vieram do cache e só 1.7k foram processados.
- **Subagentes em paralelo.** O llama-server faz batching contínuo: 4 agentes juntos geram 2,5× mais que 1 sozinho.
- **Especulação ngram-mod.** Quando o modelo copia código que já está no contexto (`edit`, reescrita), ele "adivinha" dezenas de tokens por passo. Não precisa de modelo draft.
- **Contexto enxuto.** São 9 ferramentas com descrições curtas, e agentes e skills entram no prompt só com nome e uma linha. O prompt inicial tem cerca de 1.5k tokens (a v1, com MCPs, passava de 8k).
- **KV cache q8_0 + flash attention.** Metade da VRAM do KV com perda desprezível. Com o modelo híbrido (DeltaNet), cabem 262k de contexto por slot.

## Isolamento

O `bash` do agente roda em [bubblewrap](https://github.com/containers/bubblewrap), com cerca de 2 ms de overhead e sem daemon:

- só o projeto atual existe em `~/repos` (o resto vira tmpfs vazio)
- `$HOME` é falso e persistente (`~/.local/share/forge/home`): não há `~/.ssh`, tokens nem configs. Caches de cargo, npm e uv ficam lá.
- os toolchains do host (`~/.cargo/bin`, `~/.rustup`, …) entram somente-leitura
- subagentes `readonly` usam um overlay descartável: compilam e rodam testes, mas nada que escrevem chega ao disco
- as ferramentas de arquivo checam o caminho real (seguindo symlinks) contra o escopo
- rede ligada por padrão (para instalar pacotes), GPU desligada; os dois mudam em `[sandbox]`

`git push` falha dentro do sandbox de propósito: você faz o push.

## Agentes e skills

Os subagentes embutidos (em [agents/](agents/)) são `explorer` (somente leitura e rápido, sem thinking), `coder` e `reviewer` (somente leitura). O agente principal delega com a ferramenta `task`, e várias chamadas na mesma resposta rodam em paralelo.

Para criar os seus, use markdown com frontmatter em `~/.config/forge/agents/` ou `<projeto>/.forge/agents/`:

```markdown
---
name: tester
description: Escreve testes para um módulo e garante que passam.
tools: read, write, edit, glob, grep, bash
readonly: false
thinking: true
max_turns: 40
---
You write thorough unit tests...
```

**Skills** ficam em `~/.config/forge/skills/*.md` ou `.forge/skills/*.md` (com `name` e `description` no frontmatter). O prompt carrega só a descrição, e o corpo entra quando o modelo chama `skill`. Assim dá para ter muitos skills sem estourar o contexto.

**Memória do projeto:** se existir `FORGE.md`, `AGENTS.md` ou `CLAUDE.md` na raiz do projeto, ele entra no system prompt.

## Configuração

O padrão é [forge.toml](forge.toml) (embutido no binário). Para sobrescrever só o que quiser, use `~/.config/forge/forge.toml`:

```toml
[engine]
profile = "inkling2-mini"   # trocar de modelo

[sandbox]
gpu = true                  # liberar /dev/nvidia* para projetos de ML
```

Perfis incluídos:

- `qwen36`: Qwen3.6-35B-A3B, testado.
- `inkling2-mini`: Inkling 2 Mini da Thinking Machines. Ainda **não testado aqui**: rode `forge pull inkling2-mini && forge engine up inkling2-mini`.

## Código

| arquivo | o que faz |
|---|---|
| [src/llm.rs](src/llm.rs) | cliente SSE do llama-server, slots, timings, fallback de tool calls em texto |
| [src/agent.rs](src/agent.rs) | loop do agente, subagentes, pool de slots, skills, compactação |
| [src/tools.rs](src/tools.rs) | read, write, edit, glob, grep (walker paralelo do ripgrep), bash, fetch |
| [src/sandbox.rs](src/sandbox.rs) | bubblewrap |
| [src/engine.rs](src/engine.rs) | build/up/down/status/pull/bench da engine |
| [engine/Dockerfile](engine/Dockerfile) | llama.cpp v1.1.1 + CUDA 13, só sm_120, AVX-512 nativo |

A v1 (Python + LangChain + MCP) continua no branch `main`.
