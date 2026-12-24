from vector_core.utils.cache import CacheConfig, TTLCache


def test_overwriting_full_cache_preserves_other_keys() -> None:
    cache: TTLCache[int] = TTLCache(CacheConfig(max_size=4, eviction_ratio=0.5))
    for index, key in enumerate("abcd"):
        cache.set(key, index)
    cache.set("d", 9)
    assert [cache.get(key) for key in "abcd"] == [0, 1, 2, 9]
    assert cache.stats.evictions == 0
    cache.set("e", 4)
    assert [cache.get(key) for key in "abcde"] == [None, None, 2, 9, 4]
    assert cache.stats.evictions == 2
