import numpy as np

from gptcache import Cache, cache
from gptcache.adapter.api import init_similar_cache
from gptcache.manager import CacheBase, VectorBase, get_data_manager
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation

d = 8


def mock_embeddings(data, **kwargs):
    return np.random.random((d, )).astype('float32')


def init_aerospike_cache(cluster_definition, namespace, cache_scope, embedding):
    """Use an explicitly owned SC namespace and share the scalar connection."""
    scalar = CacheBase(
        "aerospike", cluster_definition=cluster_definition,
        namespace=namespace, cache_scope=cache_scope,
    )
    try:
        scalar.create()
        vector = VectorBase(
            "aerospike", scalar_storage=scalar, dimension=embedding.dimension, metric="L2",
        )
        cache_obj = Cache()
        init_similar_cache(
            cache_obj=cache_obj, embedding=embedding,
            data_manager=get_data_manager(scalar, vector),
        )
        return cache_obj
    except BaseException:
        scalar.close()
        raise


def run():
    from gptcache.adapter import openai

    vector_stores = [
        'faiss',
        'milvus',
        'chromadb',
        'docarray',
        'redis',
        'weaviate',
        'lancedb',
    ]
    for vector_store in vector_stores:
        cache_base = CacheBase('sqlite')
        vector_base = VectorBase(vector_store, dimension=d)
        data_manager = get_data_manager(cache_base, vector_base)

        cache.init(
            embedding_func=mock_embeddings,
            data_manager=data_manager,
            similarity_evaluation=SearchDistanceEvaluation(),
        )
        cache.set_openai_key()

        answer = openai.ChatCompletion.create(
            model='gpt-3.5-turbo',
            messages=[{'role': 'user', 'content': 'what is chatgpt'}],
        )
        print(answer)


if __name__ == '__main__':
    run()
