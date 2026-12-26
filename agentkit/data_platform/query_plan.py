"""Pure question planner from the frozen retrieval experiment, without model imports."""

import re


def split_query(q):
    """Split independent requests; retain condition clauses and quoted strings."""
    q = q.strip()
    slots = []
    q = q.replace("§", " ")

    def save(m):
        slots.append(m[0])
        return f"§{len(slots) - 1}§"

    masked = re.sub(r'“[^”]*”|"[^"]*"|《[^》]*》', save, q)
    masked = re.sub(
        r"(?:^|[，,。；;：:\s])(?:其[一二三四五]|第[一二三四五1-5](?:个问题|点)?|[1-5一二三四五])[、.．，,：:）)]\s*",
        "；",
        masked,
    )
    ask = r"怎么|如何|哪里|多久|多少|何时|为啥|为什么|哪[个里张些一]|什么|是否|能否|能不能|会不会|吗|怎么办|哪个|谁|为何|可否|几[次天秒]|咋|多长"
    masked = re.sub(r"^(?:我想知道|请问|想了解|请分别说明|帮我查一下)[：:，, ]*", "", masked)
    masked = re.sub(r"(?:另外|还有)?(?:再)?问一下[：:，, ]*", "；", masked)
    chunks = re.split(
        r"[？?；;。\n]+|(?:另外|此外|同时还想问|还想问|以及|并且|还有一个问题|还想知道|另一个问题是|顺便问(?:一下)?)[，,：:]?",
        masked,
    )
    parts = []
    for c in chunks:
        c = c.strip(" ，,：:")
        if not c or re.search(r"(?:请分别说明|以下问题|几个问题|两个问题|分别回答)$", c):
            continue
        buf = ""
        for x in re.split("[，,]", c):
            if (
                buf
                and re.search(ask, buf)
                and re.search(ask, x)
                and not re.match("如果|当|假如", buf)
            ):
                parts.append(buf)
                buf = ""
            buf += ("，" if buf else "") + x
        if buf:
            parts.append(buf)
    parts = [re.sub(r"§(\d+)§", lambda m: slots[int(m[1])], p) for p in parts]
    parts = list(dict.fromkeys(p for p in parts if len(p) >= 3))
    if len(parts) > 5:
        parts = parts[:4] + ["；".join(parts[4:])]
    if len(parts) < 2:
        return [q]
    if len(re.findall(r"XR\d+", q.upper())) == 1 and all(len(x) < 10 for x in parts[1:]):
        return [q]
    for i in range(1, len(parts)):
        if re.match(r"会不会|那它|那这个|结束后|之后|然后|还要|还能|该怎么", parts[i]):
            parts[i] = parts[i - 1][-40:] + "，" + parts[i]
    return parts


def grams(s):
    return [m[0] or m[1] for m in re.finditer(r"[a-z0-9]+|(?=([\u4e00-\u9fff]{2}))", s.lower())]


def alternate_action_query(part: str) -> str | None:
    """Try a nominal form of a short action clause without dropping the time or question."""
    verbs = {"关": "关闭", "开": "打开", "删": "删除", "存": "保存"}
    match = re.fullmatch(
        r"(关闭|打开|删除|保存|安装|上传|下载|提交|导出|导入|启动|重启|退出|切换|关|开|删|存)"
        r"([\u4e00-\u9fff]{2,8}?)(之前|之后|前|后|时)(.{1,50})",
        part,
    )
    if not match:
        return None
    verb, subject, when, rest = match.groups()
    if re.search(r"[不没无未别再的了]", subject):
        return None
    return subject + verbs.get(verb, verb) + when + rest


# Domain vocabulary for candidate retrieval only. It cannot change the question
# given to the generator, satisfy an ID filter, or create a new source.
_SYMPTOMS = (
    (r"提前|滞后|早[了点一]|晚[了点一]|不同步|对不上|慢了|快了|延迟", "偏移 同步"),
    (r"有回音|回声|重音|听到两次", "音轨重叠 回声"),
    (r"没(?:有)?声|无声|没录上|听不到|静音|听不清", "无声 音轨"),
    (r"说话|说的|讲的|讲话|解说|人声|旁白", "讲解 配音 录音"),
    (r"没录全|录不完|不完整|前面|前半|后半|只剩|只有一段|尾巴|少了一段", "片段 缺失 截断"),
    (r"中断|断了|停了|停掉|卡住|卡顿|停止|断开", "停止 中断"),
    (r"录制|录完|录的|拍视频|视频|录了|能录|录到|录像", "录制 录像"),
    (r"旧版|老版|历史|以前", "历史版 版本"),
    (r"发出|上传|传不上|传到|发了|发送", "发送 上传"),
    (r"文件夹|去哪|找不着|找不到|没保存|没了|不在电脑", "保存 下载 文件"),
    (r"拍的图|照片|抓拍|拍照|截图", "静帧 拍摄"),
    (r"网络|断网|离线|重连", "离线 重连"),
)


def symptom_terms(part):
    """Return a small set of distinct search terms for short colloquial questions."""
    if len(part) > 52:
        return []
    context = []
    if re.search(r"音|听|拍手|录音|解说", part):
        context.extend(["音轨", "音频"])
    if re.search(r"秒|分钟", part) and re.search(r"录|断|停|时长|上限|超|满", part):
        context.extend(["录像", "时长", "上限"])
    terms = [
        term
        for pattern, words in _SYMPTOMS
        if re.search(pattern, part)
        for term in words.split()
        if term not in part
    ]
    return list(dict.fromkeys([*terms, *(t for t in context if t not in part)]))[:6]
