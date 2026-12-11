# Curriculum How-To per Fine-Tuning (Agente B / Rust)

Questa cartella contiene schede YAML leggibili e generalizzate (zero riferimenti a progetti privati) che insegnano al modello **ragionamento (`thinking`), procedura e sintassi Rust** in linea con le convenzioni di sviluppo (safety, tipi validati, bounds, concorrenza, security, workflow di Agente B).

## Categorie

| Cartella | Scopo | Verifica automatica |
|---|---|---|
| `01_pattern_rust/` | Pattern Rust critici: parsing bounded, confinamento path, tipi segreti, concorrenza, Tokio cancellation safety, progress monitor | `cargo build` + `cargo clippy -- -D clippy::all` + `0 panic_paths` + `cargo test` |
| `02_procedura_agente/` | Procedura Agente B: intake/scope check, piano transiente, `blocked` su ambiguità/guasti non-prodotto, handoff `REPORT.md` in italiano | Verifica schema & leak audit |
| `03_diagnostica_repair/` | Multi-turno: errore reale `rustc`/Clippy → ragionamento sulla causa → fix pulito in 1 round | `cargo build` + `cargo clippy -- -D clippy::all` + `0 panic_paths` |
| `04_anti_pattern/` | Schede contrastive: cosa NON fare e perché (lock attraverso `.await`, permit rilasciato su drop, `map_err` che nasconde cause, `Debug` su segreti) | Verifica schema & (se presente `rust_verify`) `cargo` + `clippy` |

## Formato di una scheda `.yaml`

```yaml
id: pattern-secret-newtype
category: 01_pattern_rust
conventions: ["§6 Safety, types and errors", "§7 Secrets, cryptography and audit"]
title: "Tipo validato per segreti non stampabili e non clonabili"

# Turni della conversazione (1 turno = user -> assistant; multi-turno = repair)
turns:
  - user: |
      Richiesta chiara e generalizzata...
    thinking: |
      Ragionamento passo-passo: invarianti, confini di trust, errori tipizzati,
      trappole da evitare, scelte di ownership...
    assistant: |
      Risposta finale (con eventuale blocco ```rust ... ```).

# Opzionale: se presente, compile_curriculum.py estrae il blocco ```rust
# dall'ultimo turno assistant e lo verifica con cargo build + clippy + test!
rust_verify:
  deps: ""          # es. riga Cargo.toml per tokio / rayon
  max_panic_paths: 0
  tests: |
    use super::*;
    #[test]
    fn works() { ... }
```

## Compilazione in JSONL per Tinker

```bash
cd finetune
.venv/bin/python scripts/compile_curriculum.py
```

Produce `data/curriculum_train.jsonl` e `data/curriculum_val.jsonl` con blocchi `{"type": "thinking", "thinking": ...}` nativi per `tml_v0` (Inkling-2-Mini) e `qwen4_high_reasoning` (Qwen4-35B-A3B).
