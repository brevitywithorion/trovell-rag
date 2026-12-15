# Measurements

Every number the website quotes is measured, and every measurement says
what it was measured on. This file is where the numbers come from; the
website fetches it and cannot quote anything that is not in it.

The measurements are produced by `scripts/measure_performance.py`, which
uses the production code paths — `trovell.pipeline.ingest_document` and
`trovell.retrieval.retrieve_and_rerank` — because a number measured
against a reimplementation of the product is a number about the
reimplementation.

```bash
python scripts/measure_performance.py \
    --corpus <the 23 scored fixture directories> \
    --queries <questions.jsonl> \
    --query-limit 50 \
    --out docs/measurements.json
```

`OCR_ENABLED=1` and `OCR_PROVIDER=rapidocr` must be set: without them
the two scanned documents in the corpus cannot be read, they fail to
ingest, and the measurement describes a product that does not ship.
The script wires the OCR adapter the way the service, the worker and
the CLI wire it, and reports how many documents failed.

## What Trovell costs

**Machine:** Apple M4, 16 GB · Python 3.12.13 · **PDF backend:**
pdfplumber (MIT) · **store:** SQLite (`trovell_local.db`) · **embedder:**
bge-large, 1024-d, over HTTP at `http://localhost:11434/v1` · **OCR:**
RapidOCR · **chunker:** balanced

Measured on the same 23 documents the comparison below uses.

| Measurement | Value |
|---|---|
| Documents ingested | 23 of 23, 0 failed |
| Chunks written | 1,102 |
| Ingesting the corpus (parse + chunk + embed + store) | 160.9 s |
| Resident, serving search | 89 MB |
| Peak, during the ingest | 1,284 MB |
| Resident, after the ingest, in the same process | 795 MB |
| Search p50 / p95 — retrieval only | 1 ms / 2 ms |
| Search p50 / p95 — including the query embedding | 42 ms / 53 ms |

Two search numbers, because they answer different questions. *Retrieval
only* is what the vector store and the ranking cost — about a
millisecond. *End to end* is what a user waits for, and it is
dominated by the round trip to the embedding endpoint — which is in
Ollama's process, not ours.

**What the 1,284 MB peak is.** The peak resident set of the ingest
process itself, over those 23 documents, with RapidOCR loaded in that
process. It is not comparable with the peak in the comparison table
below: that one is each system's own parsing process over the same
corpus, and it is a different measurement of a different job.

**Resident** is measured in a process that never ingested anything: a
server that has just read a corpus holds that corpus in memory, and
that is not the number a deployed server runs at. The same process
after the ingest holds 795 MB, because the allocator does not give the
memory back. A worker that ingests continuously should be recycled
between batches.

**The embedder is a separate process.** bge-large costs about 670 MB
inside Ollama, and it is in none of the numbers above.

**The chunk count is the same in both tables** — 1,102 here and 1,102
in the comparison below. Two different code paths, the same result,
which is the check that the cost measurement and the retrieval
comparison are describing the same product.

## The comparison

Against Docling and Unstructured, on 23 documents and 700 questions,
each system using its own parser and chunker and the same embedding
model:

| system | R@5 | 95% CI | parse | peak RSS |
|---|---|---|---|---|
| trovell | 0.762 | 0.675 – 0.843 | 69 s | 989 MB |
| docling | 0.691 | 0.566 – 0.804 | 468 s | 3,099 MB |
| unstructured | 0.621 | 0.502 – 0.733 | 169 s | 854 MB |

**What the peak RSS is.** The peak resident set of each system's own
parsing process, over the 23 documents of the benchmark corpus — the
memory one process held at its highest. The embedder ran in a separate
process and is in none of these numbers. These are the numbers the
website's benchmark table quotes, and they are the ones in
`docs/benchmark/headline.json`.

**360 of the 700 questions have not been human-reviewed** — the hard,
implicit and unanswerable tiers. The numbers above are provisional
until they are.

Retrieval accuracy is on par with Docling: the difference is inside the
noise band at this corpus size, and the report prints the interval
rather than a number without one. The separation is in cost.

These numbers come from the evaluation harness in the `trovell-benchmarks`
repository, and so does everything behind them: the corpus, the
questions, the scoring, and the commands to re-run it.

```bash
python -m eval_v2.compare --root eval_v2 --corpus-root . --split all \
    --only-scored --chunkers native \
    --retrieval hybrid,bm25_only,embeddings_only \
    --bootstrap 1000 --top-k 10 --systems ours \
    --out docs/benchmark/run_ours.json
```

The full record of the latest run — every number, what it was measured
on, and the commands to reproduce it — is in
[`latest_benchmarks.md`](../latest_benchmarks.md).

## The chunk-packing diagram

The website's chunk diagram is a drawing of what the shipped chunker
does, so it comes from the shipped chunker:

```bash
python scripts/dump_chunk_packing.py \
    --document tests/parsing_fixtures/26_gov_docx/source.docx \
    --out ../trovell-web/src/lib/chunk-packings.json
```
