# Changelog

All notable changes to this project are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed — the product is now **Trovell**

The product was renamed from Atrium to Trovell. The domain is
`trovell.tech`; the PyPI distribution is `trovell-rag`; the console
script is `trovell`.

**This is a breaking change.** Everything below moved. `pip install
trovell-rag` installs alongside `atrium-rag` rather than upgrading it,
so an existing install keeps working until you remove it.

| Before | After |
| --- | --- |
| `pip install atrium-rag` | `pip install trovell-rag` |
| `atrium` (console script) | `trovell` |
| `import atrium` / `from atrium.x import …` | `import trovell` / `from trovell.x import …` |
| `atrium.AtriumSetupError` | `trovell.TrovellSetupError` |
| `ATRIUM_DATA_DIR`, `ATRIUM_PDF_BACKEND`, `ATRIUM_BIND` | `TROVELL_DATA_DIR`, `TROVELL_PDF_BACKEND`, `TROVELL_BIND` |
| `atrium_local.db` | `trovell_local.db` |
| `atrium-data` (Docker volume) | `trovell-data` |
| `python -m atrium.worker` | `python -m trovell.worker` |
| `python -m atrium.healthcheck` | `python -m trovell.healthcheck` |
| `github.com/yash-0503/atrium-rag` | `github.com/yash-0503/trovell-rag` |
| `security@atrium-rag.space` | `security@trovell.tech` |

**The `atrium` console script still works** for one release and prints
a deprecation notice. It will be removed in the next release.

**Re-ingesting replaces, it does not duplicate.** The chunk id is a
UUID derived from the document, the strategy, the position and the
content, namespaced under the product's name — so the ids changed with
the rename. That is harmless: a re-ingest deletes the previous version
of the document by `doc_id` and writes the new one, so a document
ingested under the old name and re-ingested under the new one holds one
copy, not two. Verified against the local store.

**Existing corpora are migrated, not orphaned.** On first use, an
`atrium_local.db` next to a `trovell_local.db` that does not yet exist
is renamed, along with its WAL and shared-memory sidecars. A corpus
left behind under the old name would otherwise be invisible: the
search would return `[]` with no error, which is indistinguishable from
"nothing matched". A `trovell_local.db` that already exists is never
overwritten, and the old file is left in place rather than deleted.

### Added

- `CHANGELOG.md` — this file.
- A regression test for the corpus migration
  (`tests/test_local_db_migration.py`).
- `docs/PUBLISHING_TO_PYPI.md` — how to publish the package, and how
  to point the old `atrium-rag` release at the new one.
- `docs/DOMAIN_SETUP.md` — the DNS, Vercel and email records for
  `trovell.tech`.

### Changed — the benchmark was re-run

The published numbers were measured on the pre-rename engine, under a
`precise` chunker preset. The corpus, the questions, the embedder and
the competitors are unchanged; the engine and the preset are not.

| | before | now |
|---|---|---|
| Trovell R@5 | 0.700 | **0.762** |
| Trovell R@10 | 0.769 | **0.821** |
| Trovell MRR | 0.574 | **0.599** |
| Trovell parse time | 88 s | **57 s** |
| Trovell peak RSS | 1016 MB | **976 MB** |

The competitors re-ran on the same machine and are within noise of
their previous numbers (Docling 0.688, Unstructured 0.622). The
paired bootstrap still places the difference against Docling inside
the confidence interval at R@5, and outside it at R@10.

### Fixed

- The `context_rich` chunking preset stripped the section path from
  every searchable chunk. The preset re-chunks a parent's text to make
  its children, and that text carries no heading element, so the
  children were written with `section_path: []` and an embedding with
  no heading context — while the parents kept the correct path. Every
  hit from a `context_rich` corpus therefore reported an empty
  `section_path`, and the dense ranking lost exactly the signal the
  preset exists to add. A child now carries the path of the parent it
  was cut from, and its embedding carries the heading breadcrumb: on
  the 29-document benchmark corpus the share of `context_rich` chunks
  carrying a section path goes from 23% to 92%, and the share whose
  embedding carries a heading breadcrumb from 28% to 97%. A corpus
  ingested before this change keeps its empty paths until it is
  re-ingested.

- Page numbers were fabricated for every non-PDF format. The parser
  counted a document's headings and wrote the count into the page
  number, so a three-page document with ten headings reported "page
  11", and a document with 10 001 headings was refused by
  `MAX_PAGES_PER_DOCUMENT` as a 10 001-page document. A page number is
  now reported only where the file carries a page boundary of its own
  — PDF pages, DOCX page breaks, PPTX slides, EPUB chapters. HTML,
  Markdown, XLSX, ODT, TXT, CSV and JSON report no page at all; their
  headings are numbered into a new `section_index` field, which is
  carried on the chunk, in the stored payload, and in the search
  response next to `page_number`.

  **This is a breaking change for anything that read `page_number`
  off a non-PDF chunk.** It is now `null` for those documents, where
  it used to carry a heading count. A corpus ingested before this
  change keeps its old numbers until it is re-ingested.

- The local store's default file name no longer orphans a corpus across
  the rename (see above).

- The pgvector backend created no indexes at all: every search was a
  sequential scan over the whole table with a full sort, and every
  ingest deleted by scanning the whole table. It now builds an HNSW
  vector index (cosine), a partial one for the v1 child filter, and a
  `doc_id` index, all concurrently so the table stays readable while
  they are built.

- The pgvector backend read the stored vector dimension wrong (it
  subtracted a 4-byte header pgvector does not add), so every startup
  against an existing corpus aborted with a dimension mismatch. A
  column declared as a bare `vector` — which takes any dimension — is
  now accepted as it is.

- The pgvector backend now says so, instead of failing, when the
  server's pgvector is too old for the vector index (0.5 or newer is
  needed).

- The live pgvector tests work in a schema of their own. They used to
  drop the `chunks` table in the server's own schema, which destroyed
  the corpus of any server the test suite was run against.

### Changed

- The compose stack pins the pgvector image to
  `pgvector/pgvector:1.0.0-pg16` instead of floating on `latest`. The
  tag decides the pgvector version and the PostgreSQL major version.
  Coming from the old image is a PostgreSQL 15 → 16 bump: remove the
  `pg-data` volume and re-ingest.

- The container image sets the environment variables the product
  actually reads. It set `OLLAMA_BASE_URL`, which nothing reads (the
  product reads `EMBED_BASE_URL`), so the image's embedding endpoint
  was inert; and it set `QDRANT_HOST=qdrant` without `VECTOR_DB`, so a
  plain `docker run` used SQLite while carrying a hostname for a
  service that is not there. The image now sets `EMBED_BASE_URL` and
  leaves the vector store to the deployment, which selects it (and the
  host it is at) together in `.env.docker`.
