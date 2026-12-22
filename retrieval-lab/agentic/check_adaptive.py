from adaptive import anchors, cover, expand


def test_bridge_comes_from_title_only():
    bridge, alt = expand("旧版31秒传不上", "XR11111 历史版时长。云视觉与音轨")
    assert bridge == "历史版"
    assert "31秒" in alt and "上传" in alt and "云视觉" not in alt


def test_duration_and_dedup():
    assert anchors("55秒和30秒，55秒的解说") == ["55秒", "30秒", "解说"]


def test_rewrite_without_bridge():
    assert expand("半分钟没声音", "XR11111 其他。")[1] == "30秒默认无声"


def test_priority_and_diversity():
    rows = [{"file": x} for x in "aabccd"]
    assert cover([[0, 1, 3], [2, 4, 5]], rows) == [0, 2, 3, 5, 1]


def test_overlap():
    rows = [{"file": "a"}] * 6
    assert cover([[0, 1], [0, 2], [0]], rows) == [0, 2, 1]
    assert cover([list(range(6))], rows) == list(range(5))


def test_primary_slots():
    rows = [{"file": "a"}] * 10
    assert cover([[i, i + 5] for i in range(5)], rows) == list(range(5))
