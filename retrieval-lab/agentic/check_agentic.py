from engine import split_query
from evaluation import score, groups_for
from corpus import load, corpus
import pytest


@pytest.mark.parametrize(
    "query",
    [
        "为什么拍照是黑屏？哪里能看回放？",
        "录像怎么保存，字幕如何校准",
        "我想知道录像能录多久以及静帧在哪里下载",
        "1.相机如何授权？2.文档如何导入？",
        "回放为什么没声音；另外云端上传哪些照片",
        "复盘时遇到两个问题，请分别说明。其一，如何保存录像？其二，如何设置音量？",
    ],
)
def test_split(query):
    assert len(split_query(query)) == 2


def test_condition():
    q = "如果相机被占用，怎么恢复预览？"
    assert split_query(q) == [q]
    q = "怎样查找“相机？还是录像？”这一段？"
    assert split_query(q) == [q]


def test_matching():
    assert score([{"a", "b"}, {"a"}], ["a", "b"])["complete"]
    assert score([{"a", "b"}, {"a"}], ["a", "a"])["recall"] == 0.5
    assert not score([{"a"}], ["b"] * 5 + ["a"])["complete"]


def test_labels():
    db = {x["code"]: x for x in corpus()}
    cases = {x["case_id"]: x for x in load("开发集.json")["cases"]}
    for item in load("等效来源复核.json"):
        assert (
            item["alternate"]["excerpt"].split()[0]
            in groups_for(cases[item["case_id"]], db)[0]
        )
    for c in cases.values():
        if c["category"] == "编号定位":
            assert len(groups_for(c, db)[0]) == 1
