# Demo GIF of the README (D51, D52): render with `vhs demo/demo.tape` from the
# repository root. Needs the API on 127.0.0.1:8000 (make api or make compose-up-gpu),
# Ollama with DQ_MODEL for the explanations, and `make data` and `make inject`.

Output demo/demo.gif

Require curl
Require jq
Require uv
Require less

Set Shell bash
Set FontSize 16
Set Width 1400
Set Height 820
Set Padding 20
Set TypingSpeed 35ms
Set WaitTimeout 180s
Set WaitPattern /\$\s*$/

# Plain prompt, no leftovers from earlier renders.
Hide
Type "export PS1='$ ' LESS='-R' && rm -f rules.json report.md && clear"
Enter
Sleep 500ms
Show

Type "# 1. Ask the LLM for rules on the clean Penguins dataset (API, qwen4:35b-iq2s)"
Enter
Type "curl -s -F file=@data/raw/penguins/penguins.csv -F null_values=NA localhost:8000/suggest-rules | jq .rules > rules.json"
Enter
Hide
Wait
Show
Type "jq -c '.rules[]' rules.json"
Enter
Sleep 5s

Type "clear"
Enter
Type "# 2. Run the rules on a new batch with injected errors; the LLM explains each failure"
Enter
Type "uv run python -m dq_copilot.report eval/data/penguins/penguins.parquet rules.json --explain --out report.md"
Enter
Hide
Wait
Show
Sleep 3s

Type "less report.md"
Enter
Sleep 6s
Type "/## Explanations"
Enter
Sleep 8s
Type "q"
Sleep 500ms

# Leave no files behind.
Hide
Type "rm -f rules.json report.md"
Enter
