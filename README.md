# Margin

Ask questions about a folder of notes. Margin finds the passages that matter, a model running in Ollama on this PC writes a short answer, and each claim cites its passage. The passages sit in the margin beside the answer, with your search words underlined.

```
python margin.py                          # indexes Programming Stuff and opens http://127.0.0.1:8702
python margin.py "C:\Users\me\Notes"      # any folder of .md / .txt files
python margin.py --model llama3.2:3b
python margin.py --selfcheck
```

**How it works.** Every `.md`, `.txt` and `.rst` file is split into passages of about 900 characters at paragraph breaks, keeping line numbers. A question is matched with BM25, the ranking formula behind most search engines, so no embedding model is needed. The top six passages go to the model with instructions to answer only from them and cite like `[2]`. The answer streams in as it's written.

- Hover a citation to light up its passage, and click a passage to expand it.
- `node_modules`, `.git`, virtual environments and build folders are skipped.
- The header dot is green when Ollama is running and the model is installed.

**Privacy.** Nothing leaves the PC. The server listens on 127.0.0.1 only, rejects requests addressed to any other host name, and only accepts questions sent as JSON, so other websites can't read your notes through it.

Tested on Programming Stuff (895 files, 9,415 passages, indexed in about a second). Asked "Which agent won the hackathon and how fast was it?", qwen2.5:7b answered "DeepSeek (free tier)… 81.6 seconds" and cited the hackathon report.

Uses only the Python standard library, plus Ollama.
