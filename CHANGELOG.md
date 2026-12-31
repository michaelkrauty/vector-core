# Changelog

## [3.0.2] - 2026-12-31

Existing collections, vocabularies, caches and fingerprints stay valid.

### Fixed

- Fragments of a passage keep `page_starts` and `pdf_text_version` when a collection is migrated to another embedding model. mcp-docs 3.6 stores with them where the pages of a PDF begin, and hits in a fragment had no page number after a migration.

## [3.0.1] - 2026-12-30

### Changed

- Commands need about a third less CPU time. `run_cli` lets Python look for garbage only rarely while a command runs, and not once more in everything at the end.

## [3.0.0] - 2026-12-30

Existing collections, vocabularies, caches and fingerprints stay valid, and a migration that was begun with 2.0.3 can be finished with this release.

### Changed

- **Breaking:** the package calls the REST interface of Qdrant itself and no longer depends on `qdrant-client`, which took more than a second to load. A command that searches needs about 0.6 seconds of CPU time instead of 1.8. `QdrantStorage.get_client()` returns the client in `vector_core.storage.rest`, which has the methods that this package and its users need, and which raises the errors defined there. The models for points, filters and queries are in `vector_core.storage.models`. Those of `qdrant-client` are still accepted.
- A reply of Qdrant that is not complete and valid is an error, before anything is written or deleted because of it.

### Added

- `VECTOR_EMBEDDING_DOCUMENT_PRIORITY`, or `document_priority` in an embedding profile, adds an integer `priority` to embedding requests for documents, for servers that can let queries go first. It changes neither fingerprints nor cache keys.

## [2.0.3] - 2026-12-26

### Changed

- Opening a Qdrant client skips the synchronous server version probe and its compatibility warning. This saves one HTTP request per client.
- Generation listings for a specific collection no longer count points in unrelated collections. Embedding fingerprints and stored indexes are unchanged.

## [2.0.2] - 2026-12-26

Embedding fingerprints, stored generations and cache keys are unchanged. No reindex is required. A migration interrupted under 2.0.0 or 2.0.1 can be continued with this release.

### Changed

- `vector-core-embed rollback` needs `--target` if the active generation already came from a rollback, so repeating the command after an interruption, or running it twice at once, no longer undoes it. The library call is unchanged.
- `vector-core-embed prune` keeps finished builds that were never published unless `--include-building` is given.
- `vector-core-embed plan` exits with 2 for a collection that does not exist, like `migrate`.

### Fixed

- A process killed while it publishes an index for the first time no longer leaves the index unusable, and searches no longer fail during a healthy first publication. For an index that held data before its first migration, `migrate` repairs what such a crash left behind under 2.0.1.
- `migrate` continues a finished build whose publication was interrupted. Earlier releases discarded it and embedded everything again.
- With a global concurrency limit, a document request waits for a free slot up to its whole retry budget. Under 2.0.1 it could fail after one request timeout and abort a healthy migration. Requests of one client are served in order.

## [2.0.1] - 2026-12-26

Embedding fingerprints, stored generations and cache keys are unchanged. No reindex is required.

### Fixed

- Migration and rollback check the vectors of every fragment before publication. Resuming repairs damaged groups and drops orphaned fragments without embedding completed sources again. Replacing a group by UUID no longer risks deleting its parent.
- Publication records the pending switch before changing the alias. Cancellation waits for the outcome, and an ambiguous first switch can no longer lead readers back to stale data. Pruning keeps pinned generations and skips indexes with missing or conflicting active aliases.
- An embedding request can no longer wait forever for its first slot or for a server that sends a slow trickle of data. Concurrent cached requests with the same retry budget share service failures as well as successes, and changing a returned vector cannot corrupt another result.
- Query batches skip a busy cache writer instead of disabling the cache. Bulk lookups compute the embedding fingerprint once per batch of keys.
- A vocabulary reader sees words added or retired by another process without waiting for cache expiry. Term frequencies and document counts come from one SQLite snapshot. Registration validates frequencies in batches, and small edits no longer scan unrelated contributions.
- Hybrid search breaks ties within the candidate window before applying the limit. Grouped search fetches a shared winner only once. Disabled branches do no work. Failed or cancelled embedding, search and upsert batches wait for sibling requests to finish cleanup.
- Concurrent Qdrant callers share health checks and reconnects. A late probe cannot replace a newer connection.
- Concurrent profile edits preserve each other's changes. A broken active profile no longer prevents switching to a valid one, and nonfinite weights, timeouts and cache settings are rejected. Listing profiles and inspecting the cache no longer load network clients.

### Testing

- The test suite uses temporary storage and runs Qdrant integration tests only when `VECTOR_CORE_TEST_QDRANT_URL` names a disposable server.

## [2.0.0] - 2026-12-23

Embedding fingerprints are unchanged, so no index is embedded again. Existing indexes keep working, but their keyword vectors gain the new tokens and weights only when their documents are indexed again, for example with `index_all(force=True)`. Processes still running 1.14 can share the vocabulary, caches and databases during the upgrade.

### Breaking changes

- Hybrid search with equal weights needs Qdrant 1.16 or later, the first release with a configurable RRF constant. Its scores now follow the documented formula, as those for unequal weights already did, so they are much smaller than before.
- `GlossaryToolHelper` and the module `vector_core.glossary.tools` are gone. Use `GlossaryStore` and `GlossaryIndexer`.
- The default settings are read when they are first used instead of on import, so that is when a wrong environment variable raises its error.
- An embedding request that fails because the service is unavailable raises `EmbeddingUnavailableError` once its retry budget is spent, and so does a server error that opens the circuit breaker. It is a `CircuitBreakerOpenError`, and so still an `EmbeddingServiceError`, but handlers for the former now also see the first failures of an outage.
- Document embedding requests retry for up to ten minutes instead of three attempts. A caller that makes someone wait for a single write, or holds a lock meanwhile, should pass a shorter `retry_timeout`.
- `GlossaryIndexer.index_all()` skips unchanged entries whose stored points are intact, and returns the number it indexed, unless called with `force=True`, which also deletes the points of entries no longer in the store.
- `vector-core-embed` no longer accepts abbreviated options, such as `--app` for `--apply`. Arguments and configuration that cannot work exit with 2 even if only noticed later, and with `--json` every error is an `{"error": {"code", "message"}}` object on stdout. A problem with the environment, the config file or a profile has the code `config_error`, and leaves `--help` and `--version` working.

### Added

- `vector_core.cli_utils`, conventions for command line tools built on this library: `run_cli` and `handle_broken_pipe`, `sanitize_terminal_text`, `emit_json`, `emit_error`, `make_error_payload`, `extract_error_info`, `make_list_envelope`, `warn_truncated` and `suggest_command`. Importing it loads only the standard library.
- MCP helpers. `mcp_error_result` builds a tool result that clients recognize as a failure, `wrap_mcp_error_envelope` turns the error dicts a tool returns into such results without hiding its signature, and `strip_tool_schema_titles` removes the titles Pydantic generates from every tool schema while keeping parameters named `title`.
- `embedding_document_retry_timeout_seconds` (600) and `embedding_query_retry_timeout_seconds` (5) bound how long requests keep retrying, as settings, profile keys and client arguments. Indexing and migrations now outlast a backend restart, while a query fails soon enough to fall back to keyword search. Waits grow from 1 to 30 seconds, and connecting is given up after 5 seconds.
- `retry_timeout`, an argument of every embedding method, `FactIndexer.index_fact()` and `GlossaryIndexer.index_entry()`, replaces that budget for one call.
- `bm25_k1` (1.2) and `bm25_b` (0.75), as settings, arguments of `GlobalVocabulary` and overrides of `vectorize_document`.
- `GlobalVocabulary.registered_tokens()`, `QdrantStorage.scroll_records()` and `vector_core.storage.sparse_indices()` tell an indexer which tokens a stored document was counted with. An indexer that updates the vocabulary incrementally needs them for documents indexed by 1.x, whose names were split differently. `FactIndexer` uses them.
- `vector-core-embed` has `--version` and `-q`/`--quiet`, and accepts `--json` before the subcommand too.
- Migration plans count sources with damaged fragment groups (`invalid_lineage_sources`) or without a sparse vector (`missing_sparse_sources`) and orphaned fragments, and `MigrationPlan.blockers` says what would keep the result from being published. Plans and builds warn about it at once instead of failing after the last document.
- `FactIndexer.index_all()` reports how many facts `failed`. They keep the points of an earlier run, also when it was their text that could not be tokenized.

### Changed

Search quality:

- Document vectors for keyword search use BM25 weights, which limit the effect of repeated terms and discount long documents. The vocabulary database gains two columns for document lengths, filled from what it already records.
- Identifiers are indexed whole as well as in parts, so a document with the exact name scores for it on top of its parts. Capitalized and alphanumeric names such as `MAX_RETRIES`, `RTX3090`, `LLMs`, `k8s` and `http2` are no longer cut short or dropped.
- Misspelled query words also match when two adjacent letters are swapped (`cahce`). Words under five letters and names with digits or underscores must match exactly, and words under nine letters within one edit, so an unknown `cron` no longer finds `crown`.
- Results with equal scores come in a stable order, and hybrid search reads at least `limit` candidates from each side, so a limit above 50 is no longer cut short.

Speed:

- `import vector_core` and its packages load their contents, the settings included, on first use, and `vector-core-embed --help` loads no backend.
- Binding to a ready index no longer sends a probe if the dimension is configured, and the tokenizer file is parsed only for a text long enough to need it. What the tokenizer adds to every text is measured once and remembered next to the embedding cache.
- Query embeddings are kept in the persistent cache too, under hashed keys, so a new process can reuse them. The text of a query is not stored. In memory the least recently used entry is evicted, and different queries no longer wait for each other.
- A query looks up only its own words in the vocabulary, which is loaded only to correct a misspelled one, incremental vocabulary updates read only the words they add, and a query waiting for a request slot checks for one every 5 ms.
- Hybrid search with unequal weights or grouping fetches the payloads of its final results only, and leaves out any that no longer match by then. `ensure_payload_indexes` sends requests only for indexes that are missing or declared differently.
- Migrations embed `batch_size * concurrency` sources together by default, read sources in larger pages without their dense vectors, and before taking the collection lock catch up with writers and build the payload indexes, so writers wait only briefly.
- `FileDiscovery` walks directories with far fewer system calls, `detect_changes_fast` reads only files that may have changed, and deleting a fact or following the fact graph uses an index.

### Fixed

- A failed batch no longer discards the vectors of batches that had completed, nor leaves the other requests of the same call running. This holds for `embed_all`, with a configured or detected dimension, and for multimodal inputs.
- Connections that break during a request (`httpx.NetworkError`, `httpx.RemoteProtocolError`) are retried.
- Reconnecting to Qdrant no longer closes the connection under requests that are still running, and `QdrantStorage.close()` also closes the connections it replaced.
- Hybrid search applies its two weights exactly. It used to take them as equal if they differed by less than 0.001, whatever the ratio of small ones.
- Closing an `EmbeddingClient`, or losing its persistent cache, while another call was using that cache could crash the interpreter.
- A write to the fact, glossary or hash registry database that times out waiting for a lock is rolled back. It used to leave the connection in an unfinished transaction, which could make its later writes fail.
- Filters in `FactStore.query()` and `list_summaries()` compare lowercase forms of all letters instead of only ASCII ones.
- `FactIndexer.index_all()` indexes facts again that were modified since their point was written, which now includes a change in the status of a source, and stops at an outage instead of waiting it out for every fact. It also replaces keyword vectors that refer to a vocabulary deleted since, along with the cache directory.
- `FactStore.update_source_status()` with an empty `content_hash` no longer changes every source, and no other process can change a fact while `FactStore.update()` checks and writes it.
- Deleting a fact or glossary entry from the index no longer deletes points of other types that refer to it in a shared collection.
- Overwriting a key in a full `TTLCache` no longer evicts other entries.
- Errors no longer show API keys or the credentials in a URL, whether they concern settings, arguments or a failed embedding request.

## [1.14.0] - 2026-12-22

### Added

- Multimodal embeddings. `MultimodalInput` holds ordered `TextPart` and `ImagePart` parts, and `EmbeddingClient.embed_multimodal`, `embed_multimodal_single` and their `_cached` variants send each input as one request of `text` and `image_url` content parts. Chat-template and vision control tokens are removed from text parts. Images come from `inline_bytes` (for query images that are not stored) or a `MediaStore`, and must match their digest. Text-only models, token-ID clients and unsupported modalities raise `EmbeddingModalityError`, and an oversized request raises `EmbeddingRequestTooLargeError` before it is sent.
- `normalize_image` applies EXIF orientation, flattens transparency (including premultiplied alpha) onto white, scales 16-bit samples to 8 bits, downscales within a pixel and dimension budget, rejects decompression bombs and re-encodes deterministically. It needs the new `media` extra (Pillow).
- `MediaStore` keeps images by SHA-256 digest under the shared data directory, written atomically with private permissions. Symlinks and foreign files in it are never listed or deleted.
- Settings and profile keys `modalities`, `media_max_pixels`, `media_max_dimension`, `media_format`, `media_jpeg_quality` and `visual_query_instruction`. `VECTOR_EMBEDDING_MODALITIES` takes a comma-separated list.
- `build_embedding_source`, `parse_embedding_source` and `resolve_shared_embedding_input` store and recover a point's multimodal source under `embedding_source`. Unknown schemas fail closed, and `resolve_shared_embedding_text` rejects such payloads.
- Migrations re-embed media sources from the `MediaStore`. A target model that cannot embed a source receives a dormant copy, without a dense vector and marked `embedding_dormant`, which a later migration to a capable model embeds again, even within the same document space. `MigrationPlan` reports `media_sources` and `dormant_media_sources`, and `MigrationResult` reports `dormant_sources`.
- `vector-core-embed media gc` deletes stored images that no collection references, including retained and building generations, once they are older than `--days` (default 7). It is a dry run unless `--apply` is given.
- `embed_single` and `embed_single_cached`, sync and async, accept a per-call request `instruction`.

### Changed

- `EmbeddingIdentity` records `supported_modalities` and `media_preprocessing`. Text-only identities omit both, so their fingerprints, manifests and cache keys are unchanged, and `document_fingerprint` never includes them, so enabling images keeps existing indexes.
- Embedding transport failures other than connection errors and timeouts, such as a reset connection, raise `EmbeddingServiceError` and count toward the circuit breaker.
- Requires pydantic-settings 2.7 or later.

## [1.13.0] - 2026-12-07

Upgrade and restart every process sharing an index together. Older releases lack the new migration guards and can re-embed an upgraded index.

### Added

- Shared embedding profiles in `embedding.toml`, with an `active` default and per-server overrides in `[servers]`. Environment variables take precedence unless a profile is passed explicitly in code or with `--profile`, and a warning is logged when `VECTOR_EMBEDDING_MODEL` disables the selected profile. `VECTOR_EMBEDDING_CONFIG` moves or disables the file, `VECTOR_EMBEDDING_PROFILE_NAME` selects a profile, and `VectorCoreSettings.for_service()` and `EmbeddingClient.from_settings()` build settings and clients from one.
- The `vector-core-embed` command lists and selects profiles, shows generations, plans and runs migrations, rolls back, prunes old generations, and inspects or purges the embedding cache. Pruning and purging are dry runs unless `--apply` is given.
- `run_embedding_migration` builds a new generation without the collection lock, then takes the lock to copy what changed and publish. Interrupted builds resume. `plan_embedding_migration` reports what a migration would do without writing anything.
- `rollback_embedding_migration` publishes a retained generation again. It embeds only points added or changed since cutover, and needs no embedding backend if there are none.
- `list_embedding_generations` and `prune_embedding_generations` inventory and delete generations. Pruning never deletes an active generation and keeps the newest retained one by default.
- `VECTOR_EMBEDDING_AUTO_MIGRATE` (`always`, `auto` or `never`) and `VECTOR_EMBEDDING_INLINE_MIGRATION_MAX_POINTS` control whether binding a client may re-embed an existing index. The default, `always`, is the previous behavior. Clients built with `EmbeddingClient.from_settings()` use the policy of their own settings.
- Embedding requests can carry a bearer token, a per-role `instruction`, and `dimensions`, and inputs can have per-role suffixes. `EmbeddingClient.discover_model_info()` reports the models a backend serves.
- Cached embeddings record their namespace. `EmbeddingCache.stats()` counts entries by namespace, and `delete_by_namespace()` and `clear_all()` delete them.

### Changed

- With `cache_namespace` set, changing only the endpoint or its credentials no longer re-embeds an index; without it, the endpoint stays part of `document_fingerprint`, as nothing else tells two deployments apart. Bearer API keys are never part of the identity. Changing only query formatting or the tokenizer library version no longer re-embeds an index. Generations are matched by `EmbeddingIdentity.document_fingerprint`, which covers only what affects stored document vectors.
- Embedding cache keys no longer include the endpoint, so moving a backend keeps its cache. Upgrading from 1.12.x causes a one-time persistent embedding cache miss, because the new document-space key does not match earlier entries.
- A client's first read no longer waits for the collection lock when the active generation already holds its embedding space.
- Migrations embed several sources per request and skip the fragment scroll for sources with a single fragment.
- HTTP 429 is retried, and a numeric `Retry-After` is honored up to one minute on retryable responses.
- An embedding base URL may end in `/v1`.

### Fixed

- Two servers configured with different models no longer re-embed a shared index back and forth. Returning to a model the index has already left is refused unless requested explicitly.
- A published index whose alias is missing raises an error instead of falling back to the stale legacy collection or creating an empty index, and a manifest from a newer release is no longer treated as unmanaged.
- `FactIndexer.index_all(force=True)` no longer deletes every fact point before embedding, so a backend outage cannot empty the index. Stale facts are deleted after the pass, and stored points with malformed markers are replaced.
- Fact reads by an already-bound client no longer wait for the collection lock.

## [1.12.1] - 2026-11-02

### Fixed

- Glossary searches by an already-bound client no longer wait for the collection lock. `GlossaryIndexer.search` bound its target through `ensure_embedding_collection` with the glossary payload indexes, and 1.12.0 takes the lock for every call that requests payload indexes, so a glossary search still queued behind any write holding the lock. Searches now use `current_embedding_binding` first and fall back to the locked bind, which ensures the indexes, only when the client is unbound or its generation is no longer current. The glossary indexes are keyword indexes that only speed up filtering.

## [1.12.0] - 2026-11-02

### Added

- `current_embedding_binding(storage, logical_name, embedder)` returns a client's existing binding without taking the collection lock when it is still current: the client's identity is already resolved and unchanged, the active alias still names the bound generation, and that generation still has the bound schema and manifest. Otherwise it returns `None`. It never probes identity, embeds, migrates or writes. `EmbeddingClient.resolved_identity()` returns the identity a client has already resolved, without contacting the backend.

### Changed

- Reads by an already-bound client no longer wait for the collection lock (#54). `ensure_embedding_collection(lock_held=False)` without `payload_indexes` returns a binding that `current_embedding_binding` confirms without locking. Before, every read entered the exclusive cross-process lock just to confirm its binding, so a search waited for any write holding it, such as a long indexing pass or a note update embedding its chunks. First binds, superseded or changed generations, identity changes, every call that requests payload indexes (which re-ensures them on each call, as before) and every `lock_held=True` call take the lock as before. A replacement published right after the check leaves that one read on the previous generation, which publication keeps; the client's next locked operation fails closed or rebinds, as a read bound just before the publish would.

## [1.11.0] - 2026-11-01

### Changed

- Query embeddings go ahead of document embeddings at the cross-process concurrency limit (#60). With `VECTOR_EMBEDDING_GLOBAL_CONCURRENCY` set, every waiter had the same chance at a freed slot, so the many batch requests of a bulk re-index in one process won nearly every release and searches in other processes waited behind them, for minutes in one observed case. While any process is waiting on a request made with `role="query"`, or on the identity probe that gates the first search in a new process, document requests for the same endpoint and model no longer take a free slot. A search now waits only for requests already in flight. In-flight requests are never interrupted and the limit is never exceeded; document requests resume as soon as no query is waiting. A waiting query marks itself with a shared `flock` on a per-scope `interactive.lock`, which the kernel releases if its process exits, so nothing can be left behind. Processes still running an older release do not observe the mark, so restart every process sharing the backend to get the full effect.

## [1.10.2] - 2026-11-01

### Fixed

- Fuzzy query-token matching is about a hundred times faster (#58). `vectorize_query` matches each query token that is not in the vocabulary to its closest vocabulary token, and that search scored every candidate with a pure-Python edit distance, which cost about half a second per unknown token on a 160k-token vocabulary. Consumers that build query vectors on the event loop stalled for seconds on a query with a few misspellings. Candidates are now grouped by length once per vocabulary snapshot and scored with rapidfuzz, which takes a few milliseconds per token. Matches and similarities are unchanged: the same length window, threshold, normalization and tie order apply.
- Fuzzy matching no longer resolves a query token to a vocabulary token that no stored document contains. Token IDs are append-only, so a token whose last document was removed stays in the vocabulary with a document frequency of zero, and a misspelling could match it in place of a live term. Exact matches are unchanged.

### Changed

- New runtime dependency on `rapidfuzz` (`>=3.9,<4`). `levenshtein_distance` and `levenshtein_similarity` now use it and return the same values as before.

## [1.10.1] - 2026-11-01

### Fixed

- Opening an SQLite store no longer fails with `database is locked` when several threads or processes open the same new database at once (#36). Switching a fresh database to WAL needs a lock upgrade, and SQLite returns `SQLITE_BUSY` immediately for that upgrade, without waiting, when waiting could deadlock, so the configured busy timeout never applied. The journal-mode step now retries within that same timeout budget, and nothing else is retried. This affects every store built on `ThreadSafeSQLiteStore` (glossary, facts, vocabulary, embedding cache, hash registry), which several servers open at the same time on startup.
- Two processes initializing a new vocabulary database at once could both try to insert its schema version and one would fail with a unique-constraint error. The insert is now conflict-safe and the stored version is read back and validated.

## [1.10.0] - 2026-10-31

### Added

- Payload index declarations accept full index parameters as well as bare schema types. `QdrantStorage.ensure_payload_indexes`, `QdrantStorage.ensure_collection_with_indexes` and `ensure_embedding_collection(payload_indexes=...)` take `(field, schema)` pairs typed as the new exported `PayloadIndexSchema` (`PayloadSchemaType` or Qdrant's index parameter models), so a consumer can declare a tokenized full-text index with `TextIndexParams`, for example for case-insensitive keyword matching. Existing declarations behave exactly as before.

### Fixed

- An embedding migration builds each declared payload index from its declaration instead of from the source generation's schema for the same field. A changed declaration was previously built with the stale parameters first and only corrected by the next bind. Indexes that exist only on the source are still carried over unchanged.

## [1.9.0] - 2026-10-31

### Added

- `upsert_fragment_group` and `replace_fragment_group` accept an optional `on_commit` callback that runs once the new group is stored. A cancellation during the journal cleanup that follows still raises a plain `CancelledError`, so callers can tell it apart from a write that never landed without any change to cancellation semantics. The journal is removed even if the callback raises.

### Fixed

- The facts vocabulary contribution now describes exactly the facts with a stored point, and single-fact writes keep it that way (#33). `index_fact` applies an incremental delta before vectorizing, so a term a fact introduces reaches that fact's own sparse vector, and a re-index replaces the token set read back from the fact's stored point instead of adding a duplicate document. An empty contribution is rebuilt from the stored facts rather than the fact store, so facts that were never written are not counted. `delete_fact_index` retires the fact's contribution only after its points are deleted. A failed embed or upsert reverts the delta, cancellation included, unless the cancellation arrives after the write was stored. A failed vocabulary write is logged and the fact is still indexed.
- `index_all` retires every fact it registered but did not write, whether that write failed, the pass aborted, or it was cancelled. Incremental runs register facts that already have a point with the tokens that point holds. Run `index_all(force=True)` once to repair counts that drifted before this release.

## [1.8.1] - 2026-10-04

### Fixed

- Embedding HTTP 502, 503, and 504 responses now share the existing three-attempt retry budget and exponential backoff with connection failures and timeouts. Retries preserve prepared inputs and request ordering; exhaustion retains the final HTTP status, response, and cause without singleton fallback. Input rejections and other HTTP errors remain non-retryable.

## [1.8.0] - 2026-10-02

### Added

- Opt-in token-ID embedding transport encodes complete role-formatted inputs with the configured local tokenizer and sends OpenAI-compatible arrays of ID arrays. It preserves source strings, lossless split offsets, input validation, response ordering, and retry behavior without adding or removing special tokens beyond the configured tokenizer policy. The server must accept token IDs with the exact same vocabulary mapping.
- Token-ID identities and cache keys include the transport mode and tokenizer implementation, version, and content hash. Text remains the default and retains its existing identity serialization and fingerprints. Serialized request budgets measure actual ID payloads independently of semantic identity.

## [1.7.0] - 2026-10-02

### Changed

- Embedding methods now preserve complete inputs or reject them explicitly. Character, byte, and token limits are deployment settings with no model-family capacity defaults. Oversized inputs raise a typed validation error rather than silently truncating queries or documents. Local token counting has explicit special-token and backend-overhead policies.
- Embedding identity and cache preprocessing are fenced from older truncated vectors. Raw input retention and historical collection generations remain intact.

### Added

- A lossless source-span splitter budgets role and optional contextual prefixes with bounded tokenizer work. Consumers can index every span independently without changing the one-vector-per-input embedding API.
- Serialized HTTP request budgeting splits batches without shortening individual inputs. Transport limits are separate from model context and embedding identity.
- Source-preserving fragment migration and writer helpers retain canonical IDs, full raw payloads, and original sparse vectors, while derived points independently represent later spans. Explicit lineage and coverage metadata support validated regeneration and stale-fragment retirement.
- Optional grouped hybrid search retrieves distinct groups from each enabled branch before rank fusion, preserving entity-level coverage when one source has many matching fragments.
- Glossary fragment results retain the canonical expansion and display definition through winner-only hydration, while matched snippets remain separate and stored children stay small.
- Fragment group replacement durably journals the prior group and compensates partial writes, stale-child cleanup failures, and cancellation. Failed rollback retains exact recovery inputs and raises an explicit recovery-required error. This does not imply cross-request atomicity for concurrent readers or process crashes.
- Recovery journal serialization and filesystem synchronization run off the event loop, with cancellation settling workers and cleaning unused journals before releasing writer locks.
- Byte-only embedding limits bound source slicing before UTF-8 encoding, keeping splitter work linear for large retained inputs.

### Upgrade notes

Configure the actual embedding deployment's capacity and matching tokenizer explicitly. Stop older writers before migrating to the fragment-aware representation, and upgrade every writer sharing a logical collection. Migrations retain old generations and publish only complete candidates. Query inputs exceeding configured limits now fail explicitly; applications must choose any multi-query policy themselves. Source reconstruction must exclude derived fragment records, while search should include them.

## [1.6.1] - 2026-10-01

### Fixed

- Dense collection migration no longer duplicates retained document content into an additional embedding-input payload field. When the exact input already exists in `content`, a validated `embedding_text_field="content"` reference preserves source-independent reconstruction without doubling large payloads. Existing explicit embedding inputs retain precedence and are preserved unchanged.
- Migration upserts are bounded by their serialized UTF-8 REST body size instead of the scroll page's point count. Requests use a conservative 30 MiB budget and retain server-confirmed strong ordering. An oversized individual point fails with its ID and measured size, preserving the original collection and leaving the candidate unselected.
- Migration errors now retain exception types and wrapped causes when an upstream transport exception has an empty message.

## [1.6.0] - 2026-10-01

### Added

- Embedding identities cover the configured model, deployment namespace, endpoint, resolved vector dimension, and preprocessing. Configuration changes can automatically rebuild dense indices into retained physical collection generations. An atomic discovery pointer selects a replacement only after its complete build; vector operations always use an immutable physical target. Unknown legacy identity requires rebuilding rather than backfilling an unverifiable model stamp.
- Migration preserves original collections, point IDs, payloads, and sparse vectors. Interrupted candidates remain unselected and retries start clean. Returning to an earlier model rebuilds from the current generation rather than reusing its stale historical index. Coordinated operation locks prevent upgraded local writers from racing migration, and superseded clients cannot write to a different embedding space.
- Glossary and fact indexers participate in automatic generation resolution and retain their full embedding input. Glossary mutations prepare the generation before changing SQLite source records. Legacy document, fact, and note-chunk vectors rebuild from retained text; legacy note summaries use a canonical metadata summary with explicit provenance. Legacy glossary definitions recover from verified SQLite records when retained payloads were truncated.

### Changed

- Embedding methods distinguish document and query roles, with document as the backward-compatible default. Formatting profiles and optional local-tokenizer limits are included in embedding identity and cache separation. Install the `tokenizer` extra to use a local tokenizer JSON without model downloads.
- Collection metadata updates preserve generation identity and readiness markers. Dense-only migrations do not register duplicate sparse-vocabulary contributions.

### Upgrade notes

Stop legacy writers before an initial migration: older binaries do not participate in the new locking protocol. Cooperating processes must share the migration lock directory. Keep deployment namespaces immutable for a given model artifact and serving behavior; the embeddings protocol cannot independently attest model weights. Retained generations require additional storage and are not automatically deleted. Their payloads and vectors remain available for source-independent recovery; returning the configuration to an older model normally rebuilds current content instead of restoring an outdated corpus.

## [1.5.0] - 2026-09-04

### Added

- **`EmbeddingClient.embed_all()` can now reuse embeddings through an opt-in persistent cache.** Set `VECTOR_EMBEDDING_CACHE_NAMESPACE` to an immutable model-artifact/deployment fingerprint to enable it, and change it whenever weights or serving behavior change. Cache keys include that fingerprint, API endpoint, requested model, output dimension, cache and preprocessing versions, and the hash of the effective post-truncation text. Reads and writes are bulk transactions, vectors use compact binary float32 storage, duplicate inputs are embedded once and scattered back in exact input order, and corrupt or incompatible values are discarded. Cache initialization and I/O fail open to ordinary embedding.
- **Embedding HTTP attempts can be limited across processes sharing one backend.** `VECTOR_EMBEDDING_GLOBAL_CONCURRENCY` configures the endpoint/model-scoped capacity, with `0` retaining the previous per-process-only behavior. POSIX `flock` slot files retain stable inodes and are released on cancellation, process exit, or fork inheritance. A persistent capacity manifest rejects mixed nonzero configurations for the same scope. Slots cover each actual HTTP attempt but not cache hits or retry sleeps.
- **Sparse vectors can be mapped back to their current vocabulary tokens.** `GlobalVocabulary.get_tokens_by_indices()` returns every requested append-only index and raises on an unknown index rather than returning a partial mapping. `register_codebase_frequencies()` atomically replaces a large contribution from pre-aggregated frequencies, `get_codebase_ids()` includes contribution-only registrations, and `rebuild_aggregate_doc_frequencies()` restores each global frequency from the sum of recorded contributions without changing append-only token IDs. The vocabulary constructor accepts an optional SQLite synchronous mode for consumers with an external durability protocol. `file_lock()` and `async_file_lock()` now support optional POSIX shared/read locking through `shared=True`; both lock modes retain parent ownership when a forked child unwinds an inherited context.

### Changed

- Embedding responses are validated for exact result count, unique and complete indices, configured dimension, and finite numeric values before they can be returned or cached. A configured dimension of `0` is inferred from the first valid response.
- Collection metadata upserts request server-confirmed completion with strong ordering, preventing an older delayed metadata write from overtaking a newer model/deployment marker.

## [1.4.3] - 2026-09-01

### Fixed

- **File locks now retain a stable inode for the lifetime of their lock namespace.** The synchronous and asynchronous context managers unlinked the lock pathname after releasing it, so a waiter that had already opened the old inode could later acquire it while a new arrival acquired a replacement inode. Both then entered the protected section concurrently. Normal release, age-based stale cleanup, and forced cleanup now leave the empty lock file in place; `flock` itself is released automatically when descriptors close, including after process death. The cleanup APIs remain callable for compatibility and return zero.

## [1.4.2] - 2026-08-20

### Fixed

- **MCP tool registration verification now supports the stable MCP Python SDK v2 API.** The development dependency allowed any SDK version but the tests and type annotations imported `mcp.server.fastmcp.FastMCP`, which SDK v2 removed in favor of `mcp.server.MCPServer`. A clean `uv sync` therefore resolved SDK v2 and failed during test collection before exercising the library. The MCP dependency groups now require the v2 line, and the helper and its real-server tests use `MCPServer` while retaining the defensive registry fallbacks for layout changes.

## [1.4.1] - 2026-07-25

### Changed

- **Development dependencies moved from an extra to a PEP 735 dependency group.** `uv sync` installs a dependency group by default but skips an extra unless it is named, so the project environment was left without pytest and `uv run pytest` silently fell through to whatever pytest was on `PATH`. That interpreter brought its own installed `vector-core`, meaning the suite could report on a copy of the library other than the checkout under test. Running `uv sync` followed by `uv run pytest` now tests this working tree.

  Contributors installing with pip need `pip install -e . --group dev` (pip 25.1+) instead of `pip install -e ".[dev]"`; the README covers both. Deployments that want a lean environment can pass `uv sync --no-default-groups`.

## [1.4.0] - 2026-07-25

### Fixed

- **Every Qdrant request now carries the configured `qdrant_operation_timeout` instead of silently falling back to qdrant-client's five second default.** `QdrantStorage` constructed its client without a `timeout`, so the transport abandoned any request that took longer than five seconds regardless of how the setting was configured. The cost fell on exactly the operations the setting was introduced to cover, the ones whose duration scales with the size of the working set: a delete filtered on many payload values, or a bulk upsert of a large batch, exceeded five seconds and raised `ResponseHandlingException(ReadTimeout(''))`. That exception's message is empty, so a caller reported a failure that named neither a timeout nor a duration, and the setting appeared to be in force the whole time because it was declared, documented as covering bulk operations, and validated — only never read on the path that builds the client.
- **The `asyncio.timeout(qdrant_operation_timeout)` guard around `upsert_batch` is reachable again.** The guard budgeted sixty seconds for a batch while every attempt inside it was capped at the transport's five, so a Qdrant that was healthy but merely slow failed each attempt, exhausted its retry backoff, and surfaced the transport error without the budget ever binding. Both now derive from one value, so the guard bounds the operation as its message has always claimed.

### Changed

- `QdrantStorage` accepts an explicit `timeout` argument, defaulting to `qdrant_operation_timeout`. The initial-connect and reconnect paths now build the client through a single helper, so a timeout can no longer be applied to one path and forgotten on the other — the asymmetry that produced this defect.

### Upgrade notes

A request that previously failed after five seconds now has until `qdrant_operation_timeout` (default 60) to finish, so a saturated or slow Qdrant presents as a slower call rather than an immediate error with an empty message. The tighter bounds above it are unchanged and still bind first: `check_health` keeps its own five second `asyncio` limit, and hybrid search stays bounded by `search_timeout` (default 30). A deployment that relied on the old five second transport cap as a de facto liveness signal should set `VECTOR_QDRANT_OPERATION_TIMEOUT` explicitly.

## [1.3.1] - 2026-07-24

### Fixed

- **`GlobalVocabulary.update_codebase_incremental()` now establishes a codebase's document count instead of silently skipping it.** The count was moved with a bare `UPDATE`, which matches nothing for a codebase that has never called `register_codebase`. Such a codebase's tokens entered the vocabulary and its per-token contributions were recorded, but its document count stayed absent and read as zero forever. That is not a local inaccuracy: `total_docs` is the sum of every codebase's count and feeds the IDF weights used to rank results for all of them, so a corpus contributing document frequencies while reporting no documents inflates every term's apparent rarity across the whole database. Any consumer that maintains its contribution purely incrementally, rather than seeding it with a full registration first, was affected.
- **An incremental removal can no longer take back more than the codebase contributed.** `update_codebase_incremental` applied the caller's figures to the global `doc_freq` and to the per-codebase contribution independently, so removing a shared token more often than it was added consumed another codebase's share of it, leaving the aggregate below the sum of the contributions. A token now settles at `max(existing + added - removed, 0)` and one delta drives both the contribution and the global counter, so the two stay in step and a call that both adds and removes the same token settles on the same answer. Only tokens being removed have their current contribution read, so an addition-only call reads nothing, which matters because this runs inside the writer transaction.
- **Document counts and document frequencies can no longer go negative.** Query weighting is `log((total_docs + 1) / (doc_freq + 1)) + 1`. A value of -1 divides by zero and anything below it takes the logarithm of a negative number, so a single consumer's accounting drift would raise out of `vectorize_query` and take searching down for every codebase sharing the database, not only the one that drifted. Both write paths, `update_codebase_incremental` and the removal half of `register_codebase` and `unregister_codebase`, now floor at zero as a backstop behind the cap above. Neither quantity counts anything that can be negative, so the floor asserts a domain invariant rather than hiding a value that was meaningful.
- **Unregistering a codebase removes its document count even when it holds no token contributions.** `_remove_codebase_contribution` returned early when there was nothing to subtract, so a codebase whose count row existed without contributions stayed visible through `get_codebase_ids()` and was counted by `stats()`.

### Upgrade notes

An existing database cannot recover a document count the old bare `UPDATE` already discarded, because it was never written. The first incremental call after upgrading establishes the row from that call's delta alone, so an affected codebase starts counting from there rather than from its true corpus size. Consumers wanting an accurate count should re-register their corpus once with `register_codebase`, which every full or forced re-index already does.

Where a count or frequency had already been driven negative, the floor stops it getting worse but does not reconstruct the lost quantity, and the aggregate `vocabulary.doc_freq` can sit above the sum of the per-codebase contributions until the codebases involved re-register. The result is a bounded ranking inaccuracy in place of an exception on every search.

## [1.3.0] - 2026-07-10

### Fixed

- **MCP tool registration verification now discovers tools through the public `ToolManager.list_tools()` API.** `verify_tools_registered()` and `log_registered_tools()` previously probed obsolete private attributes, so current FastMCP releases always skipped verification and reported no registered tools. Both functions now share one discovery path with tolerant fallbacks for older SDK layouts, while preserving warnings when the registry cannot be inspected.

## [1.2.12] - 2026-07-10

### Fixed

- **`FactStore.find_connections()` no longer returns duplicate paths for a self-referential fact.** A fact whose subject and object are the same entity creates separate subject and object adjacency rows. The breadth-first traversal previously processed both rows and returned the same fact path twice when that entity was also the target. Each fact ID is now traversed once per entity node, while distinct facts between the same entities still produce distinct paths. (#30)

## [1.2.11] - 2026-06-20

### Fixed

- **`FactIndexer.index_fact` no longer deletes the existing point before re-indexing, so a failed re-index can no longer drop a fact from search.** Each fact maps to a single point with a stable id, so the upsert overwrites any existing point in place; the preceding delete was redundant and meant that if the embedding or upsert failed after it, the fact disappeared from search until a full reindex. Re-indexing a fact (for example on an update) is now atomic: a transient failure leaves the previous point intact.

## [1.2.10] - 2026-06-20

### Fixed

- **`find_connections(target_entity=None)` no longer duplicates an entity reachable through several facts at the maximum depth.** In all-reachable mode the BFS only marked an entity visited when it was below the maximum depth (so it could be queued for further traversal). An entity reached at exactly the maximum depth was therefore never marked, so when two or more distinct facts connected to it, it was emitted once per connecting fact, duplicating it and crowding out other distinct reachable entities once the result limit was hit. Reachable entities are now deduplicated through a separate set so each is returned once regardless of depth, without suppressing the below-max-depth traversal that the visited set still governs.

## [1.2.9] - 2026-06-20

### Fixed

- **Fuzzy query-token matching no longer drops the genuinely closest vocabulary term on a large vocabulary.** `_find_fuzzy_match` (used by `vectorize_query`, which has fuzzy matching on by default, so this is on the live query path) filtered the vocabulary to tokens within two characters of the query token's length, then kept the first `max_candidates` of them in arbitrary dictionary order before scoring. On a large vocabulary the closest match could sit past that cut and never be scored, so an unknown query token (a typo, or a rare or new identifier) could match a worse term or none at all. The candidates are now ordered by how close their length is to the target before the cap, since the length difference is a lower bound on edit distance, so the best Levenshtein candidates are the ones scored.
- **`FactStore.update_source_status` (and `SourceIntegrityManager.revalidate_sources`) no longer rewrites the status of every source when called with no selector.** With `source_type`, `source_id`, and `content_hash` all `None`, the method issued a `WHERE`-less `UPDATE fact_sources SET status = ...`, resetting every source in the table. It now returns 0 and makes no change for an unscoped call; a caller must pass at least one selector. The exposed mcp-notes tool already guards this, so this is library-level defense in depth.
- **The query field-prefix parser now handles a negated prefix such as `-path:` instead of mis-parsing it.** `extract_fields` anchored each prefix with `\b`, which can never match before a leading `-`, and tried prefixes in declaration order, so `-path:tests` was captured as the positive field `path` with a stray `-` left in the query. Prefixes are now matched longest-first and anchored on a start-of-string or whitespace boundary, so `-path:` is extracted correctly and is not shadowed by `path:`. This parser is not currently read by the bundled consumers, so the fix is latent there, but the parser is now correct.

## [1.2.8] - 2026-06-19

### Fixed

- **`SparseVectorizer.extend_vocab` now recomputes IDF for the whole vocabulary, not just the tokens in the new batch.** Each `extend_vocab` call grows the corpus size, which changes the IDF of every term, but the recompute loop only touched terms that appeared in the new documents. Existing terms absent from the batch kept an IDF computed against the smaller corpus, so they were progressively under-weighted relative to the freshly added terms, and the skew compounded with each incremental call. The recompute now covers the full vocabulary, matching `fit()`, so the method behaves as its docstring states.
- **`GlossaryStore.list_all` and `HashRegistry.list_by_status` now treat `limit=0` as "return nothing" rather than "return everything".** Both gated the SQL `LIMIT` clause on a truthiness check (`if limit:`), so `limit=0` dropped the clause and returned the full table, the opposite of SQLite's `LIMIT 0` and inconsistent with `FactStore`. The guard is now `if limit is not None:`, so `0` returns no rows and `None` still means unlimited. The shipped MCP tools route limits through `validate_limit`, which maps `0` to a default, so this is a library-contract fix with no tool-level behavior change.

### Documentation

- Corrected the `generate_point_id` docstring, which described the output as a "version 5" UUID and showed an example the function cannot produce. It emits a deterministic version-4 UUID; the docstring and example now reflect that.
- Corrected the `QueryPreprocessor.expand_camelcase` docstring example, which showed mixed-case expanded terms while the implementation lowercases them.

## [1.2.7] - 2026-06-14

### Fixed

- `FactStore.query()` and `list_summaries()` now match the `subject_type`/`object_type` filters case-insensitively, consistent with their own subject/predicate/object filters (already `LOWER()`-compared) and with the graph methods (`get_entity_facts`/`find_connections`, normalized via the lowercased adjacency table). The facts table stores types case-preserving, so a fact created with `subject_type="Person"` was findable via `get_entity_facts(entity_type="person")` but not `query(subject_type="person")` — user-reachable since the consumer tools pass types through unmodified. This completes the type-filter case-insensitivity begun in v1.2.5 (#18, which fixed `find_connections`).
- `FactStore.create()` and `update()` now reject an inverted validity interval (`valid_from` after `valid_to`) with a `ValueError`, raised before any row is written. An inverted range is never meaningful and silently made the fact unmatchable by any `valid_at` query (no date satisfies both bounds). `update()` validates the effective range — the new value where provided, otherwise the fact's existing one — so partially updating one bound into an inverted state is also rejected.

## [1.2.6] - 2026-06-13

### Fixed

- `FactIndexer.index_all()` and `_train_vocabulary()` now index the complete fact corpus instead of only the 50 most-recently-modified facts. Both called `FactStore.list_summaries()`, whose `limit` defaults to 50, so on a store with more than 50 facts "index all facts" silently left every older fact out of Qdrant — invisible to semantic fact search — and trained the sparse vocabulary on only those 50. They now iterate `FactStore.iter_all()`.
- Incremental `FactIndexer.index_all(force=False)` no longer corrupts the facts sparse-search vocabulary. It registered the `GlobalVocabulary` contribution from only the newly-indexed facts, but `register_codebase()` replaces the codebase's entire contribution, so each incremental run dropped the facts document count to the size of that run and skewed every IDF weight. Vocabulary tokens are now collected from all facts (only the new ones are still upserted), matching `NoteIndexer.index_all`. A reindex (`force=True`) fully heals a vocabulary already corrupted by prior incremental runs.

## [1.2.5] - 2026-06-12

### Fixed

- `FactStore.find_connections()` type filters (`source_type`, `target_type`) are now case-insensitive, matching how the entity adjacency table stores types (lowercased at write time). Previously, passing a type exactly as facts display it (e.g. `"Person"`) silently returned no paths; `get_entity_facts()` and `get_neighbors()` already normalized their type filters. (#18)
- `QdrantStorage.get_metadata()` no longer JSON-deserializes string values that parse as non-dict JSON. `store_metadata()` only serializes dict values, so a stored string like `"123"` or `"true"` round-tripped asymmetrically as `int`/`bool`. Only dict-shaped strings are deserialized now; all other strings come back unchanged.

## [1.2.4] - 2026-06-12

### Fixed

- `FactStore.create()` now rejects blank or whitespace-only `subject`, `predicate`, `object_value`, `subject_type`, and `object_type` with a `ValueError` raised before any database access, instead of silently storing them. All five fields feed `spo_hash`-based duplicate detection and the entity adjacency graph, so blank values corrupted both. The store validates but does not normalize — accepted values are stored exactly as given.
- `FactStore.create()` and `update()` now reject `confidence` outside the documented 0.0–1.0 range (including NaN) with a `ValueError`; both bounds remain inclusive.

## [1.2.3] - 2026-06-12

### Fixed

- `GlossaryStore.update()` no longer rejects term renames that only collide with the entry's own rows. The uniqueness check for a new term excluded nothing, so a case-only rename (`"USAF"` → `"Usaf"`) matched the entry's own `term_normalized` and raised `TermExistsError`, as did renaming a term to one of the entry's own current aliases. The check now excludes the entry being updated (mirroring how replacement aliases are validated); collisions with *other* entries' terms and aliases are still rejected.

## [1.2.2] - 2026-06-12

### Fixed

- `GlossaryStore.update()` and `create()` are now atomic: a `TermExistsError` is raised before any row is written, so a failed mutation leaves the store fully unchanged. Previously, `update()` deleted the entry's existing aliases *before* validating the replacements against other entries, and `create()` inserted the entry row before alias insertion could fail — both on a long-lived connection whose pending partial state the next successful operation would silently commit. As a backstop, any unexpected error during the write phase now rolls back the transaction instead of leaving it pending.
- Case-normalized duplicate aliases within a single `create()`/`update()` call (e.g. `["kit", "KIT"]`) now raise `TermExistsError` instead of escaping as a raw `sqlite3.IntegrityError` mid-mutation.

## [1.2.1] - 2026-06-11

### Fixed

- `FactStore` batch reads (`query()`, `get_entity_facts()`, `get_facts_by_source()`, `get_facts_by_source_status()`) now return facts in the order their IDs were selected. The internal batch read used SQL `IN (...)`, which returns rows in arbitrary order, so the `ORDER BY modified DESC` those callers request was silently lost.
- `GlossaryStore.update()` now computes `entry_hash` after alias changes are applied. Previously the hash was computed first, so an alias-only update left a stale hash stored even though aliases are part of the hashed content — defeating hash-based change detection for alias edits.
- `EmbeddingClient.embed_all()` invokes `progress_cb` after each batch completes, with a running count of embedded texts, as the parameter's documentation always implied. Previously the callback fired exactly once, at the very end, making it useless for progress reporting. The final invocation is still `(total, total)`.
- `GlossaryToolHelper.add_entry()` and `update_entry()` reject blank or whitespace-only `term`, `expansion`, `definition`, `domain`, and alias entries with an `INVALID_INPUT` error response instead of storing them, and strip surrounding whitespace from accepted values. Passing `domain=None` to `update_entry()` still clears the domain.

## [1.2.0] - 2026-05-30

### Added

- `QdrantStorage.delete_points(collection, point_ids)` deletes points by their IDs, completing the documented point-operations API (which previously offered only `delete_by_filter` and `delete_collection`). Passing an empty sequence is a no-op and sends no request to Qdrant. This is the operation a consumer needs to remove a known set of points — e.g. pruning the now-orphaned chunks of a re-indexed document whose chunk count shrank.

## [1.1.0] - 2026-05-30

### Added

- `FileDiscovery` now honors **nested ignore files** at every directory level with git's "deeper overrides shallower" precedence (including `!` re-include negations), plus `.git/info/exclude`, instead of only the repository-root `.gitignore`. The user's global `core.excludesFile` is intentionally not consulted, keeping discovery reproducible across machines.
- `FileDiscovery(ignore_filenames=...)` lets callers honor additional gitignore-syntax ignore files (e.g. a project-specific `.myignore`) at every directory level. Defaults to `(".gitignore",)`.

### Changed

- `FileDiscovery.discover()` and `scan_metadata()` now share a single internal walk so they cannot drift apart. Ignore rules (nested ignore files and `exclude_patterns` alike) are applied at file level, preserving the prior behavior where a `!dir/keep` pattern can still re-include a file under an otherwise-ignored directory.

## [1.0.5] - 2026-05-27

### Fixed

- Aligned the runtime `vector_core.__version__` constant with package metadata.

## [1.0.4] - 2026-05-25

### Fixed

- Corrected the README prerequisite from Python 3.12+ to Python 3.11+ so the
  published long description matches package metadata and tested compatibility.

## [1.0.3] - 2026-05-21

### Added

- Added `SyncEmbeddingClient`, a synchronous facade over `EmbeddingClient` that
  keeps a persistent background event loop and closes the async HTTP client on
  that same loop. This gives synchronous consumers a safe alternative to
  calling `asyncio.run()` around every embedding request.

## [1.0.2] - 2026-05-21

### Fixed

- Restored Python 3.11 compatibility by replacing Python 3.12-only generic
  function syntax in `vector_core.utils.sentinel` with a standard `TypeVar`.
- Lowered package metadata, Ruff target, and mypy target from Python 3.12 to
  Python 3.11 after validating the test suite on both Python versions.

## [1.0.1] - 2026-04-12

### Fixed

- `QdrantStorage.upsert_batch` and all four `HybridSearcher.search` code
  paths wrapped their `asyncio.timeout()` blocks with no `except TimeoutError`
  handler, so bare `TimeoutError()` (empty `__str__`) propagated out of the
  library. Downstream MCP servers using FastMCP surfaced this as
  `"Error executing tool X: "` at the client with no type, message, or
  traceback. Timeouts now raise with an operation-specific message
  (operation name, timeout value, collection, and caller scope) while
  preserving the original chain via `raise ... from e`. (#1, #2)

## [1.0.0] - 2026-03-20

Initial public release.

### Features

- **Embedding client** with circuit breaker, retry logic, and connection health monitoring
- **Embedding cache** (SQLite-backed) to avoid redundant API calls
- **Sparse vectorizer** (TF-IDF) for keyword-based search with configurable vocabulary training
- **Qdrant storage** abstraction with hybrid search (dense + sparse vectors, RRF fusion)
- **File discovery** with `.gitignore`-aware filtering and change detection
- **Query preprocessor** with synonym expansion and scope-aware parsing
- **Glossary store** (SQLite) for term definitions with vector-indexed search
- **Fact store** (SQLite) for structured facts with source tracking and vector search
- **Settings mixin** for consistent configuration across downstream MCP servers
- **Logging** with correlation IDs for request tracing
- **POSIX file locking** for safe multi-process access (Linux/macOS)
