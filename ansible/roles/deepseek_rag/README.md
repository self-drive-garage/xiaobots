# DeepSeek document retrieval

The service on `blackwells1` uses CPU-only SQLite FTS5 search with BM25 ranking. It adds up to five matching passages to the most recent user message before forwarding the request to the DeepSeek inference endpoint. It streams OpenAI chat completions, including tool calls, through the existing API key. There is no external embedding or generation service. This is lexical retrieval. Paraphrases without shared terms can miss, and citations still need checking.

Use the `deepseek-rag` model on the Mac tunnel at `http://127.0.0.1:18083/v1` for document questions. Use the direct model on `http://127.0.0.1:18081/v1` for other requests. Training takes the upstream model offline. The authenticated `/health` route checks index readiness and reports the chunk count. A chat completion checks the full path.

## Manage documents

Put UTF-8 Markdown, text or JSONL files under `/srv/deepseek/rag/documents/` on the server, with read access for group `deepseek`. Reapply the role to pick up edits or removals. Alternatively pass `deepseek_rag_sources` as a list of local file paths. Files are copied under their basenames. Use distinct basenames and reserve `deepseek-deployment.md` for the managed reference. Removing a path from the list leaves the previously copied document in place.

Each JSONL line is an object with a string `text` and optional string `title`, `source` and `tags`. Supply a page number or source URL for citations.

```json
{"title":"Parts list","text":"The fixture carries tag BX803.","source":"manual.md#fixtures","tags":"inventory"}
```

The role builds a new snapshot only when source content changes or the index needs repair. It replaces the index atomically after validation. Failed imports preserve the prior snapshot. Fresh installations include a local deployment reference so retrieval can be tested immediately.

## Migrate the prior listener

If `/opt/rivah-rag/rivian.sqlite` exists on first setup, the role takes a private read-only input copy at `/srv/deepseek/rag/import.sqlite` and indexes its document rows. The original stays untouched. Set `deepseek_rag_import` to an empty string to skip importing a legacy corpus on a new installation. Later runs continue indexing the retained copy even after the original is removed.

`deepseek_rag_stage_only=true` prepares the code and index without changing service ownership of the port. A normal deployment first verifies that the authenticated upstream advertises the configured model. It then stops the former listener, starts `deepseek-rag.service` and checks the alias and chunk count before disabling the old listener at boot. If the replacement fails, the role attempts to restart the previous listener without pulling in its legacy GPU dependency.

From the Ansible directory, run `python3 -B -m unittest discover -s roles/deepseek_rag/tests -v` to exercise retrieval, atomic index replacement, authentication, model aliasing, tool payloads and streaming using a local test server.
