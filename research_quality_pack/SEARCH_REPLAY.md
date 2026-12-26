# Web acquisition check • 26 December 2026

## Saved failure

The latest matching SQLite thread ended at 08:08:02 UTC. The web specialist returned zero rows in 5.47 seconds for `Indian Air Force official overview` and zero in 4.74 seconds for `Indian Air Force history origins`. No source, fetched page or claim reached verification. The evidence collector stopped after the empty follow-up.

In the original code, an overview used DDGS auto once per search. Only an article request had a Yahoo retry. A DDGS exception containing “no results” became an empty list. A provider returning no rows or only malformed and invalid URLs also produced an empty list. The checkpoint saved the final list length but no raw responses or rejection counts. A failed page read would have preserved the URL as metadata. Specialist credibility filtering happens after the recorded result count. Neither explains this particular zero.

## Independent live observations

A sandboxed attempt could not access the Windows certificate store and timed out. The following observations come from public calls outside that sandbox. No AI service was called.

DDGS 9.16.1 auto, original qualified phrase, 5.58 seconds. Default region `us-en`, moderate safe search, first page, 15 requested candidates. The diagnostic observed the actual DDGS HTTP client and parsers without replacing their results.

| DDGS engine | HTTP | Engine rows | Observation |
| --- | --- | ---: | --- |
| Wikipedia | 200 | 0 | OpenSearch returned zero suggestions |
| Grokipedia | 200 | 0 | No parsed rows |
| Startpage | 200 twice | 0 | No parsed rows |
| Mojeek | 200 | 0 | Challenge marker in response |
| Brave | 429 | 0 | Rate limit |
| Yahoo | 200 | 7 | Seven DDGS rows, no relative links |

The auto replay returned seven rows and the tool returned five after its discovery-only cap. Examples were the [official homepage](https://indianairforce.nic.in/) and [organization page](https://indianairforce.nic.in/organisation). Discovery alone says nothing about their readability. The old diagnostic did not count URL rejections separately. The earlier manual run also reported DuckDuckGo 202. DDGS's base engine only passes HTTP 200 bodies to extraction. The auto replay did not issue that request. The original Yahoo response is unavailable.

## Public acquisition smoke test

After the observed rate limit, the five-topic check used only the [MediaWiki full-text API](https://www.mediawiki.org/wiki/API:Search). Searches ran sequentially with the existing specialist, normal URL checks, page reader, passage selector and candidate generator. The reader stopped after one usable page per topic. Counts are provider rows, parsed records, accepted URLs and rejected URLs, respectively. No provider exceptions, rate limits or URL rejections occurred in this five-topic run.

| Query | Representative readable result | Seconds | Raw / parsed / accepted / rejected | Characters | Relevant passages | Candidate claims |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Indian Air Force | [Indian Air Force](https://en.wikipedia.org/wiki/Indian_Air_Force) | 4.59 | 3 / 3 / 3 / 0 | 2499 | 5 | 3 |
| What is retrieval augmented generation | [Retrieval-augmented generation](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) | 3.66 | 3 / 3 / 3 / 0 | 2498 | 5 | 3 |
| Renewable energy | [Renewable energy](https://en.wikipedia.org/wiki/Renewable_energy) | 4.12 | 3 / 3 / 3 / 0 | 2498 | 5 | 3 |
| Python programming language | [Python (programming language)](https://en.wikipedia.org/wiki/Python_\(programming_language\)) | 3.84 | 3 / 3 / 3 / 0 | 2500 | 5 | 3 |
| Database indexing | [Database index](https://en.wikipedia.org/wiki/Database_index) | 2.89 | 3 / 3 / 3 / 0 | 2499 | 1 | 1 |

The separate live switch test deliberately limited DDGS to its Wikipedia backend to avoid the rate-limited engine. The qualified search produced HTTP 200, zero title suggestions, and a DDGS no-results exception in 0.80 seconds. The independent full-text request for the simpler subject returned three valid URLs, one read, five relevant passages and three candidates. Total time was 5.17 seconds. Both routes in this switch test used Wikipedia, so this demonstrates different discovery mechanisms, not independent corroboration.

## Operation

The default `WEB_SEARCH_PROVIDERS` order is `ddgs,mediawiki`. A single provider disables cross-provider fallback. The existing article-specific Yahoo retry remains. Available DDGS selectors include `ddgs-yahoo` and `ddgs-wikipedia`. No new package or key is required. Run details shows per-attempt summaries under Agent activity. The source metadata records the discovery provider.

For an optional independent public diagnostic in PowerShell, use a fresh terminal. These commands send the query to real search services and read public text. They do not invoke LangGraph or an LLM.

```powershell
$env:WEB_SEARCH_PROVIDERS = "ddgs-wikipedia,mediawiki"
uv run --offline --frozen python research_quality_pack/search_smoke.py --read "Indian Air Force official overview"
```

The uv flag applies to dependency resolution. Search still requires connectivity. The diagnostic accepts at most five queries, spaces them and stops the batch on a detected rate limit. Run offline tests separately with `uv run --offline --frozen pytest tests/test_web_acquisition.py tests/test_overview_replay.py`.

An encyclopedia fallback can supply background. It does not guarantee current coverage, authoritative primary sources, independent corroboration or model-generated report quality.

