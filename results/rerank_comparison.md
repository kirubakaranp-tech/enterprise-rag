# Cross-encoder reranking

Hybrid search (weight 0.5) returns the top 20, cross-encoder/ms-marco-MiniLM-L-6-v2 reranks them and we keep the top 5.

Correct chunk rank: before reranking avg 2.0 -> after reranking avg 1.1

Extra latency: +236 ms per question (hybrid search alone: 251 ms)

Hit rate @3 -> Hybrid: 8/10 | Hybrid + rerank: 10/10

Correct chunk in the hybrid top 20: 10/10. Averages use only those questions.

| Question | Rank before | Rank after | In top 5 | Rerank ms |
|---|---|---|---|---|
| What is policy HR-204 about? | 1 | 1 | Y | 265 |
| Who owns IT-117? | 1 | 1 | Y | 287 |
| Show the details of employee E047 | 6 | 1 | Y | 227 |
| Which leave did E118 take on 2026-07-26? | 1 | 1 | Y | 209 |
| Do company laptops use BitLocker? | 1 | 1 | Y | 234 |
| Can I keep my unused vacation days for next year? | 3 | 1 | Y | 215 |
| What should I do if I fell for a fake email? | 4 | 2 | Y | 261 |
| How much more money do I get when I am promoted? | 1 | 1 | Y | 202 |
| Am I allowed to work from my hometown for a few weeks? | 1 | 1 | Y | 235 |
| What happens if I keep coming to the office late? | 1 | 1 | Y | 226 |
