from search.hybrid_search import fuse
from search.rerank import rerank
from search.search_baselines import bm25_search, vector_search


def retrieve(question, config):
    top_k = config["top_k"]
    candidates = config["candidates"]
    depth = candidates if config["use_reranker"] else top_k

    if config["use_bm25"] and config["use_vector"]:
        results = fuse(bm25_search(question, candidates), vector_search(question, candidates), depth, config["bm25_weight"])
    elif config["use_bm25"]:
        results = bm25_search(question, depth)
    else:
        results = vector_search(question, depth)

    if config["use_reranker"]:
        results = rerank(question, results, top_k)
    return results[:top_k]
