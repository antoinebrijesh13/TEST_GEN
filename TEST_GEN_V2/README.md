# TEST_GEN_V2

This directory is a separate workspace for the next iteration of the test-generation pipeline.

The first step implemented here is richer benchmark metadata extraction. It keeps the old
pipeline intact and writes new artifacts under `TEST_GEN_V2/benchmark_metadata`.

The extractor supports two modes:

- deterministic extraction only
- deterministic extraction plus optional LLM enrichment via `--with-llm`
